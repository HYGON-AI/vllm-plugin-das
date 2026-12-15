# SPDX-License-Identifier: Apache-2.0
"""CPU producer and consumer using Core's real file selection and IPC socket protocol."""
import json
import socket
import threading
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import CacheConfig, KernelConfig, LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.weight_cache.protocol import CacheConfigMismatchError

from hcu_vllm_das.strict_preload import daemon, ipc_loader


@pytest.fixture
def pair(tmp_path, monkeypatch):
    model = NS(model=str(tmp_path), hf_config=NS(), hf_text_config=NS(), is_moe=False,
               quantization=None, quantization_config=None, revision=None, dtype=torch.float32)
    parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                  enable_eplb=False, enable_expert_parallel=False, expert_placement_strategy="linear")
    runtime = NS(model_config=model, parallel_config=parallel, cache_config=CacheConfig(),
                 kernel_config=KernelConfig(), use_v2_model_runner=False, engram_config=None,
                 device_config=NS(device="cpu"), speculative_config=None)
    layer = torch.nn.Module()
    disk_loader = NS(create_model=lambda *a: layer, load_weights=lambda *a: None)
    monkeypatch.setattr(daemon.native, "get_model_loader", lambda cfg: disk_loader)
    monkeypatch.setattr(daemon.native, "init_workspace_manager", lambda *a: None)
    monkeypatch.setattr(daemon.native, "process_weights_after_loading", lambda *a: None)
    monkeypatch.setattr(daemon, "get_current_device_uuid", lambda: None)
    monkeypatch.setattr(ipc_loader.native, "check_ipc_platform_support", lambda: None)
    for fn in ("get_pp_group", "get_dp_group"):
        monkeypatch.setattr(ipc_loader, fn, lambda: NS(world_size=1, rank_in_group=0))
    monkeypatch.setattr(ipc_loader, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(ipc_loader, "get_tensor_model_parallel_world_size", lambda: 1)
    threads = []

    def start(fmt="auto", fallback=False, mode="copy"):
        producer = NS(**vars(runtime))
        producer.load_config = LoadConfig(load_format=fmt)
        owner = daemon.WeightCacheDaemon(producer, 0, 0, "unused")
        owner.model = owner.get_model()
        client = ipc_loader.IpcModelLoader(LoadConfig(
            load_format="ipc_cache", model_loader_extra_config={"mode": mode, "fallback": fallback}
        ))

        runtime.load_config = client.load_config

        def connect(timeout):
            left, right = socket.socketpair()
            left.settimeout(5)

            def serve():
                with right:
                    owner._handle_connection(right)

            thread = threading.Thread(target=serve, daemon=True)
            threads.append(thread)
            thread.start()
            return left

        monkeypatch.setattr(client, "_connect", connect)
        return owner, client

    yield NS(start=start, runtime=runtime, layer=layer, loader=disk_loader, config=model)
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_fallback_uses_negotiated_pt(pair, tmp_path, monkeypatch):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    torch.save({"w": torch.full((1,), 2)}, tmp_path / "model.pt")
    owner, client = pair.start("pt", fallback=True)
    torch.save({"w": torch.full((1,), 3)}, tmp_path / "new")
    (tmp_path / "new").replace(tmp_path / "model.pt")

    def disk_load(loader, **kwargs):
        assert loader.load_config.model_loader_extra_config == {}
        _, files, _, _ = loader._prepare_weights(str(tmp_path), None, None, True, None)
        return torch.load(files[0], weights_only=True)["w"].item()

    monkeypatch.setattr(DefaultModelLoader, "load_model", disk_load)
    assert client.load_model(pair.runtime, pair.config) == 3
    assert client._cache_key is None

    def unavailable(timeout):
        raise ConnectionRefusedError()

    monkeypatch.setattr(client, "_connect", unavailable)
    assert client.load_model(pair.runtime, pair.config) == 1


def secondary(pair, folder, kind):
    weights = {"w": torch.ones(1)}
    save_file(weights, folder / "model.safetensors")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors"}}))
    if kind == "d3":
        path = folder / "readout.safetensors"
        source = DefaultModelLoader.Source(str(folder), None, prefix="score.",
                                           allow_patterns_overrides=[path.name])
    else:
        path = folder / "whisper-large-v3" / "model.safetensors"
        path.parent.mkdir()
        source = DefaultModelLoader.Source(str(folder), None, subfolder=path.parent.name)
    save_file(weights, path)
    pair.layer.secondary_weights = [source]

    def publish():
        save_file({"w": torch.zeros(1)}, folder / "new")
        (folder / "new").replace(path)

    return publish


@pytest.mark.parametrize("kind", ["d3", "kimi"])
def test_secondary_replacement(pair, tmp_path, kind):
    publish = secondary(pair, tmp_path, kind)
    owner, client = pair.start()
    cfg = pair.runtime
    client._config = cfg
    args = (pair.config, cfg.cache_config, cfg.parallel_config, cfg.kernel_config)
    assert client._fetch_entries(*args).daemon_generation == owner.generation
    publish()
    for reload in (False, True):
        with pytest.raises(CacheConfigMismatchError, match="[Ss]econdary"):
            client._fetch_entries(*args, is_reload=reload)
    with pytest.raises(CacheConfigMismatchError, match="[Ss]econdary"):
        client.load_weights(pair.layer, pair.config)
    fresh, _ = pair.start()
    assert owner.cache_key.mismatched_fields(fresh.cache_key) == ["secondary_weights"]


@pytest.mark.parametrize("kind", ["d3", "kimi"])
def test_secondary_changed_during_load(pair, tmp_path, kind):
    publish = secondary(pair, tmp_path, kind)
    pair.loader.load_weights = lambda *a: publish()
    with pytest.raises(RuntimeError, match="[Ss]econdary"):
        pair.start()


def test_mapping_mismatch_falls_back_and_forgets_key(pair, tmp_path, monkeypatch):
    secondary(pair, tmp_path, "d3")
    owner, client = pair.start("safetensors", fallback=True)
    releases = []
    monkeypatch.setattr(client, "_send_release", lambda: releases.append(client._generation))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    # Consumer has no readout, despite using the same primary weights.
    monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: torch.nn.Module())
    monkeypatch.setattr(DefaultModelLoader, "load_model", lambda loader, **kw: loader.load_config)
    disk = client.load_model(pair.runtime, pair.config)
    assert disk.load_format == "safetensors"
    assert releases == [owner.generation]
    assert client._cache_key is None


def test_reload_checks_local_declaration(pair, tmp_path, monkeypatch):
    secondary(pair, tmp_path, "kimi")
    _, client = pair.start()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    source = pair.layer.secondary_weights[0]
    source.prefix = "other."
    with pytest.raises(CacheConfigMismatchError, match="Secondary"):
        client.load_weights(pair.layer, pair.config)
    assert client._cache_key is None
    source.prefix = ""
    client.load_weights(pair.layer, pair.config)
    assert client._cache_key is not None
    source.prefix = "other."
    with pytest.raises(CacheConfigMismatchError, match="Secondary"):
        client.load_weights(pair.layer, pair.config)


@pytest.mark.parametrize("invalid", ["external", "iterator", "parent", "nested_pattern"])
def test_unsupported_source_fails_before_loading(pair, tmp_path, invalid):
    secondary(pair, tmp_path, "d3")
    source = pair.layer.secondary_weights[0]
    if invalid == "external":
        source.model_or_path = str(tmp_path.parent)
    elif invalid == "iterator":
        pair.layer.secondary_weights = iter([source])
    elif invalid == "parent":
        source.subfolder = ".."
    else:
        source.allow_patterns_overrides = ["subdir/*.safetensors"]
    pair.loader.load_weights = lambda *a: pytest.fail("unexpected disk load")
    with pytest.raises(CacheConfigMismatchError, match="[Ss]econdary"):
        pair.start()


@pytest.mark.parametrize("different", ["root", "architecture", "revision"])
def test_foreign_daemon_cannot_choose_fallback(pair, tmp_path, monkeypatch, different):
    pair.config.hf_config.architectures = ["LlamaForCausalLM"]
    torch.save({"w": torch.ones(1)}, tmp_path / "model.pt")
    _, client = pair.start("pt", fallback=True)
    if different == "root":
        root = tmp_path / "other"
        root.mkdir()
        pair.config.model = str(root)
    elif different == "revision":
        pair.config.revision = "new"
    else:
        pair.config.hf_config = NS(architectures=["Qwen3ForCausalLM"])
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")

    def disk_load(loader, model_config, **kw):
        _, files, _, _ = loader._prepare_weights(model_config.model, None, None, True, None)
        return files

    if different == "root":
        torch.save({"w": torch.ones(1)}, root / "model.bin")
    monkeypatch.setattr(DefaultModelLoader, "load_model", disk_load)
    assert client.load_model(pair.runtime, pair.config) == [pair.config.model + "/model.bin"]


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [True, False])
def test_failed_mapping_rolls_back_registrations(pair, tmp_path, monkeypatch, mode, fallback):
    publish = secondary(pair, tmp_path, "d3")
    prior = object()
    layers = {"existing": prior}
    moe = ["existing"]
    pair.runtime.compilation_config = NS(static_forward_context=layers, static_all_moe_layers=moe)
    owner, client = pair.start(fallback=fallback, mode=mode)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    releases = []
    monkeypatch.setattr(client, "_send_release", lambda: releases.append(client._generation))

    from vllm.model_executor.layers.attention import attention
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        register_layer_for_moe_forward_op,
    )

    pair.config.is_mm_prefix_lm = False
    monkeypatch.setattr(attention, "get_current_vllm_config", lambda: pair.runtime)
    backend = NS(get_name=lambda: "TRITON_ATTN", supports_alibi_sqrt=lambda: False,
                 get_impl_cls=lambda: lambda *a, **kw: NS(supports_quant_query_input=False))

    def register(layer):
        # Use Core's real Attention and MoE registration, without running kernels.
        layer.attn = attention.Attention(1, 64, 0.125, prefix="attn", attn_backend=backend)
        layer.layer_name = "experts"
        register_layer_for_moe_forward_op(pair.runtime, layer)
        return layer

    def initialize(**kw):
        with torch.device("cpu"):
            publish()
        return register(pair.layer)

    disk = torch.nn.Module()
    monkeypatch.setattr(ipc_loader.native, "initialize_model", initialize)
    monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: register(disk))
    if fallback:
        assert client.load_model(pair.runtime, pair.config) is disk
        assert layers == {"existing": prior, "attn": disk.attn, "experts": disk}
        assert moe == ["existing", "experts"]
    else:
        with pytest.raises(CacheConfigMismatchError, match="Secondary"):
            client.load_model(pair.runtime, pair.config)
        assert layers == {"existing": prior}
        assert moe == ["existing"]
    assert releases == ([owner.generation] if fallback and mode == "copy" else [])
    assert client._cache_key is None
    assert client._watch_socket is None


@pytest.mark.parametrize("folder", ["transformer", "vision_encoder"])
@pytest.mark.parametrize("decoy", [False, True])
def test_primary_patterns_select_nested_weights(pair, tmp_path, folder, decoy):
    pair.layer.allow_patterns_overrides = ["[tv]*er/*.safetensors"]
    for sub in ("transformer", "vision_encoder"):
        (tmp_path / sub).mkdir()
        save_file({"w": torch.ones(1)}, tmp_path / sub / "model.safetensors")
    if decoy:
        save_file({"w": torch.ones(1)}, tmp_path / "model.safetensors")
    owner, client = pair.start()
    cfg = client._config = pair.runtime
    args = (pair.config, cfg.cache_config, cfg.parallel_config, cfg.kernel_config)
    if decoy:
        save_file({"w": torch.zeros(1)}, tmp_path / "model.safetensors")
    assert client._fetch_entries(*args).daemon_generation == owner.generation
    save_file({"w": torch.zeros(1)}, tmp_path / "new")
    (tmp_path / "new").replace(tmp_path / folder / "model.safetensors")
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint changed"):
        client.load_weights(pair.layer, pair.config)
    with pytest.raises(CacheConfigMismatchError, match="checkpoint"):
        client._fetch_entries(*args)
    fresh, _ = pair.start()
    assert owner.cache_key.mismatched_fields(fresh.cache_key) == ["checkpoint"]


def test_primary_selection_rechecked_before_publication(pair, tmp_path):
    folder = tmp_path / "transformer"
    folder.mkdir()
    path = folder / "model.safetensors"
    save_file({"w": torch.ones(1)}, path)
    pair.layer.allow_patterns_overrides = ["[tv]*er/*.safetensors"]

    def replace(*args):
        save_file({"w": torch.zeros(1)}, tmp_path / "new")
        (tmp_path / "new").replace(path)

    pair.loader.load_weights = replace
    with pytest.raises(RuntimeError, match="Checkpoint changed"):
        pair.start()


def test_primary_disables_implicit_pt(pair, tmp_path):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.pt")
    pair.layer.fall_back_to_pt_during_load = False
    with pytest.raises(CacheConfigMismatchError, match="No auto checkpoint"):
        pair.start()
    owner, _ = pair.start("pt")
    assert not owner.cache_key.primary.fall_back_to_pt


def test_primary_declaration_on_fresh_and_cached_reload(pair, tmp_path, monkeypatch):
    save_file({"w": torch.ones(1)}, tmp_path / "model.safetensors")
    _, client = pair.start()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    for cached in (False, True):
        pair.layer.allow_patterns_overrides = ["model.safetensors"]
        with pytest.raises(CacheConfigMismatchError, match="Primary"):
            client.load_weights(pair.layer, pair.config)
        assert (client._cache_key is not None) == cached
        pair.layer.allow_patterns_overrides = None
        client.load_weights(pair.layer, pair.config)


def test_revision_checked_even_with_cached_key(pair, tmp_path):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.pt")
    _, client = pair.start("pt")
    cfg = client._config = pair.runtime
    client._fetch_entries(pair.config, cfg.cache_config, cfg.parallel_config, cfg.kernel_config)
    pair.config.revision = "new"
    with pytest.raises(CacheConfigMismatchError, match="revision"):
        client.load_weights(pair.layer, pair.config)


@pytest.mark.parametrize("rule", ["../*.pt", "/tmp/*.pt", "symlink", "iterator"])
def test_primary_rejects_unsupported_patterns(pair, tmp_path, rule):
    if rule == "symlink":
        outside = tmp_path / "outside"
        outside.mkdir()
        torch.save({"w": torch.ones(1)}, outside / "model.pt")
        root = tmp_path / "checkpoint"
        root.mkdir()
        (root / "transformer").symlink_to(outside, target_is_directory=True)
        pair.config.model = str(root)
        rule = "transformer/*.pt"
    pair.layer.allow_patterns_overrides = iter(["*.pt"]) if rule == "iterator" else [rule]
    with pytest.raises(CacheConfigMismatchError, match="primary|outside"):
        pair.start()
