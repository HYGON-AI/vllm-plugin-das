# SPDX-License-Identifier: Apache-2.0
"""CPU producer and consumer using Core's real file selection and IPC socket protocol."""
import copy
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
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER
    parallel = NS(worker_cls=POST_MODEL_LOAD_WORKER, distributed_executor_backend="uni",
                  enable_elastic_ep=False, tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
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

    def start(fmt="auto", fallback=False, mode="copy", rank=0, draft=False, dp_rank=0):
        producer = NS(**vars(runtime))
        producer.load_config = LoadConfig(load_format=fmt)
        owner = daemon.WeightCacheDaemon(producer, rank, 0, "unused", is_draft=draft, dp_rank=dp_rank)
        owner.model = owner.get_model()
        client = ipc_loader.IpcModelLoader(LoadConfig(
            load_format="ipc_cache",
            model_loader_extra_config={"mode": mode, "fallback": fallback, "is_draft": draft},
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


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("partition", ["15,17", "16,16"])
@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
def test_pp_partition_before_export(pair, tmp_path, monkeypatch, rank, fallback, partition, mode):
    from vllm import envs
    from vllm.distributed import parallel_state
    from vllm.model_executor.models.utils import make_layers

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    pair.runtime.parallel_config.pipeline_parallel_size = 2
    pair.config.get_total_num_hidden_layers = lambda: 32
    group = NS(world_size=2, rank_in_group=rank)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: group)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "15,17")

    def build(**kwargs):
        def layer(prefix):
            block = torch.nn.Module()
            block.self_attn = torch.nn.Linear(1, 1, bias=False)
            block.self_attn.weight.data.fill_(int(prefix.split(".")[-1]) + 1)
            return block

        model = torch.nn.Module()
        model.start_layer, model.end_layer, model.layers = make_layers(32, layer, "layers")
        return model

    pair.loader.create_model = lambda *args: build()
    owner, client = pair.start(fallback=fallback, rank=rank, mode=mode)
    monkeypatch.setattr(client, "_watch_daemon", lambda: None)
    monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", partition)
    monkeypatch.setattr(ipc_loader.native, "initialize_model", build)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: "disk")
    mapped = []
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading",
                        lambda model, *a: mapped.append(model))
    if partition == "15,17":
        model = client.load_model(pair.runtime, pair.config)
        assert mapped == [model]
        assert client._cache_key == owner.cache_key
        start, end = (0, 15) if rank == 0 else (15, 32)
        assert (model.start_layer, model.end_layer) == (start, end)
        values = list(range(start + 1, end + 1))
        assert [w.item() for w in model.parameters()] == values
        monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "16,16")
        with pytest.raises(CacheConfigMismatchError, match="PP layer range"):
            client.load_weights(model, pair.config)
        for module in (ipc_loader, ipc_loader.native):
            monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
        _, fresh = pair.start(rank=rank, mode=mode)
        with pytest.raises(CacheConfigMismatchError, match="PP layer range"):
            fresh.load_weights(model, pair.config)
        assert [w.item() for w in model.parameters()] == values
        return

    exported = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exported.append(model) or export(model))
    if fallback:
        assert client.load_model(pair.runtime, pair.config) == "disk"
    else:
        with pytest.raises(CacheConfigMismatchError, match="pp_layers"):
            client.load_model(pair.runtime, pair.config)
    assert not exported and not mapped


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("source", ["auto", "pt", "d3", "kimi"])
@pytest.mark.parametrize("change", ["before", "during", "unchanged"])
def test_reload_checks_response_before_any_copy(
    pair, tmp_path, monkeypatch, mode, cached, source, change
):
    if source in ("d3", "kimi"):
        publish = secondary(pair, tmp_path, source)
    else:
        path = tmp_path / ("model.pt" if source == "pt" else "model.bin")
        torch.save({"w": torch.ones(1)}, path)

        def publish():
            torch.save({"w": torch.full((1,), 9)}, tmp_path / "next")
            (tmp_path / "next").replace(path)

    pair.layer.register_parameter("first", torch.nn.Parameter(torch.ones(1)))
    pair.layer.register_buffer("last", torch.full((1,), 2.0))
    owner, client = pair.start("pt" if source == "pt" else "auto", mode=mode)
    target = torch.nn.Module()
    target.register_parameter("first", torch.nn.Parameter(torch.full((1,), 7.0)))
    target.register_buffer("last", torch.full((1,), 8.0))
    target.secondary_weights = getattr(pair.layer, "secondary_weights", ())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    if cached:
        client.load_weights(target, pair.config)
        assert client._cache_key == owner.cache_key
        target.first.data.fill_(7)
        target.last.fill_(8)

    requested = []
    handle = owner._handle_get_state

    def respond(conn, request):
        requested.append(request["is_reload"])
        if change == "during":
            publish()
        handle(conn, request)

    monkeypatch.setattr(owner, "_handle_get_state", respond)
    if change == "before":
        publish()
    if change == "unchanged":
        client.load_weights(target, pair.config)
        assert (target.first.item(), target.last.item()) == (1, 2)
    else:
        with pytest.raises(CacheConfigMismatchError):
            client.load_weights(target, pair.config)
        assert (target.first.item(), target.last.item()) == (7, 8)
        assert (client._cache_key is not None) == cached
    if change != "before":
        assert requested == [True]
    assert client._reload_entries is None


@pytest.mark.parametrize("cached", [False, True])
def test_reload_closes_received_descriptors_on_source_change(pair, tmp_path, monkeypatch, cached):
    from hcu_vllm_das.strict_preload.host_weights import HostWeightHandle
    from hcu_vllm_das.strict_preload.protocol import TensorEntry

    path = tmp_path / "model.pt"
    torch.save({"w": torch.ones(1)}, path)
    owner, client = pair.start("pt", mode="zero_copy")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    if cached:
        client.load_weights(pair.layer, pair.config)
    received = []
    receive = HostWeightHandle.receive

    def remember(handle, conn):
        receive(handle, conn)
        received.append(handle)

    def respond(conn, request):
        torch.save({"w": torch.zeros(1)}, tmp_path / "next")
        (tmp_path / "next").replace(path)
        entries = {k: TensorEntry("param", host_weight=HostWeightHandle((1,), torch.int8))
                   for k in ("a", "b")}
        daemon.send_msg(conn, {"status": "ok", "entries": entries,
                               "daemon_generation": owner.generation})
        for _ in entries:
            socket.send_fds(conn, [b"H"], [conn.fileno()])

    monkeypatch.setattr(HostWeightHandle, "receive", remember)
    monkeypatch.setattr(owner, "_handle_get_state", respond)
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint changed"):
        client.load_weights(pair.layer, pair.config)
    assert len(received) == 2 and all(handle._fd is None for handle in received)
    assert client._reload_entries is None and client._reload_target is None


def _tiny_lm(tied):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Embedding(2, 2)
    model.lm_head = torch.nn.Linear(2, 2, bias=False)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model


@pytest.mark.parametrize("fmt", ["auto", "pt"])
@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("consumer", [True, False])
@pytest.mark.parametrize("fallback", [False, True])
def test_embedding_tie_layout(pair, tmp_path, monkeypatch, fmt, mode, producer, consumer, fallback):
    weights = {"model.embed_tokens.weight": torch.tensor([[3., 0.], [0., 1.]]),
               "lm_head.weight": torch.tensor([[0., 1.], [7., 0.]])}
    path = tmp_path / ("model.pt" if fmt == "pt" else "model.bin")
    torch.save(weights, path)

    def disk(tied):
        model = _tiny_lm(tied)
        state = torch.load(path, weights_only=True)
        if tied:
            del state["lm_head.weight"]
        model.load_state_dict(state, strict=not tied)
        return model

    pair.config.hf_config.tie_word_embeddings = producer
    pair.loader.create_model = lambda *a: disk(producer)
    owner, client = pair.start(fmt, fallback, mode)
    pair.config.hf_config.tie_word_embeddings = consumer
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: _tiny_lm(consumer))
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", lambda *a: None)
    monkeypatch.setattr(client, "_watch_daemon", lambda: None)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: disk(consumer))
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or export(model))
    if producer != consumer and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
            client.load_model(pair.runtime, pair.config)
        assert not exports
        return
    lm = client.load_model(pair.runtime, pair.config)
    x = torch.tensor([1., 0.])
    assert torch.equal(lm.lm_head(x), disk(consumer).lm_head(x))
    assert (lm.lm_head.weight is lm.model.embed_tokens.weight) == consumer
    assert (client._cache_key == owner.cache_key) == (producer == consumer)
    assert bool(exports) == (producer == consumer)


@pytest.mark.parametrize("mode", ["copy", "zero_copy", "fallback"])
def test_worker_reload_protects_shared_storage(pair, tmp_path, monkeypatch, mode):
    from hcu_adapter.bridges import vllm_model_load as bridge
    from hcu_adapter import model_load
    from hcu_vllm_das.strict_preload import activation
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.model_executor import model_loader
    from hcu_adapter.bridges import vllm_preload

    monkeypatch.setattr(model_load._mutation_guards, "callbacks", {})
    monkeypatch.setattr(activation, "_publication", None)
    monkeypatch.setattr(activation, "_lifecycle", activation.ProcessLocalLifecycle(
        runtime_action=activation.ENTRY, error_type=activation.ExtensionCommitError))
    monkeypatch.setattr(vllm_preload, "register_provider", lambda cls: None)
    monkeypatch.setattr(vllm_preload, "check_provider", lambda cls: None)
    monkeypatch.setattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER",
                        model_loader._LOAD_FORMAT_TO_MODEL_LOADER.copy())
    ctx = NS(requested_extensions=(activation.ENTRY,), requested_capabilities=(),
             vllm_version="0.33.0")
    activation.activate(ctx)
    activation.activate(ctx)
    torch.save({"w": torch.tensor([2.])}, tmp_path / "model.bin")
    pair.layer.register_parameter("w", torch.nn.Parameter(torch.tensor([2.])))
    owner, client = pair.start(mode="copy" if mode == "copy" else "zero_copy",
                               fallback=mode == "fallback")
    pair.runtime.lora_config = None
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    def initialize(**kw):
        model = torch.nn.Module()
        model.w = torch.nn.Parameter(torch.empty(1))
        return model

    monkeypatch.setattr(ipc_loader.native, "initialize_model", initialize)
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", lambda *a: None)
    monkeypatch.setattr(client, "_watch_daemon", lambda: None)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    # Socket serialization copies CPU tensors. Simulate device IPC's shared storage.
    monkeypatch.setattr(daemon.TensorEntry, "rebuild", lambda self, index: owner.model.w.detach())
    if mode == "fallback":
        def offline(timeout):
            raise ConnectionRefusedError()

        monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: copy.deepcopy(pair.layer))
        monkeypatch.setattr(client, "_connect", offline)

    def load():
        return client.load_model(pair.runtime, pair.config)

    a, b = load(), load()
    worker = NS(get_model=lambda: a, get_draft_model=lambda: None, vllm_config=pair.runtime)

    def update():
        bridge.dispatch_model_mutation(worker, operation="reload_weights", role="target")
        with torch.no_grad():
            reload_weights(pair.runtime, a, [("w", torch.tensor([9.]))], None, False)

    if mode == "zero_copy":
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            update()
        assert a.w.item() == 2
    else:
        with monkeypatch.context() as patch:
            patch.setattr(pair.config.hf_text_config, "vocab_size", 127, raising=False)
            with pytest.raises(bridge.ModelMutationError, match="attention_layout"):
                update()
            assert a.w.item() == 2
        update()
        assert a.w.item() == 9
    assert (owner.model.w.item(), b.w.item(), load().w.item()) == (2, 2, 2)

    private = torch.nn.Linear(1, 1)
    worker.model_runner = NS(get_model=lambda: private, get_draft_model=lambda: a)
    worker.weight_transfer_engine = NS(model=private)

    def start(role):
        bridge.dispatch_model_mutation(worker, operation="start_weight_update", role=role)

    start("target")
    if mode == "zero_copy":
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            start("draft")
        worker.weight_transfer_engine.model = a
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            start("target")
        worker.weight_transfer_engine.model = private
        worker.model_runner = NS(get_model=lambda: a, get_draft_model=lambda: private)
        start("draft")
        worker.speculative_config = NS(draft_lm_head_quantization="fp8")
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            start("draft")
        worker.speculative_config = None
        private.weight = torch.nn.Parameter(a.w.view(1, 1))
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            start("draft")
        with pytest.raises(bridge.ModelMutationError, match="zero_copy"):
            start("target")
    else:
        worker.speculative_config = NS(draft_model_config=copy.deepcopy(pair.config),
                                       apply_draft_overrides=lambda runtime: runtime)
        start("draft")


@pytest.mark.parametrize("fallback", [False, True])
def test_zero_copy_requires_worker_guard(pair, tmp_path, monkeypatch, fallback):
    from hcu_adapter.bridges.vllm_model_load import ModelMutationError

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    owner, client = pair.start(fallback=fallback, mode="zero_copy")
    pair.runtime.parallel_config.worker_cls = "foreign.Worker"
    monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: pair.layer)
    if fallback:
        assert client.load_model(pair.runtime, pair.config) is pair.layer
    else:
        with pytest.raises(ModelMutationError, match="foreign.Worker"):
            client.load_model(pair.runtime, pair.config)


def _qwen3_vl_moe_config(cfg):
    cfg.hf_text_config = NS(model_type="qwen3_vl_moe_text", tie_word_embeddings=True)
    cfg.hf_config = NS(model_type="qwen3_vl_moe", tie_word_embeddings=False,
                       architectures=["Qwen3VLMoeForConditionalGeneration"],
                       text_config=cfg.hf_text_config)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
def test_qwen3_vl_moe_forwarded_embeddings(pair, tmp_path, monkeypatch, mode):
    from hcu_vllm_das.qwen3_vl_tie_embeddings import _forward_to_text_config

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    _qwen3_vl_moe_config(pair.config)
    request = copy.deepcopy(pair.config)

    def construct(cfg):
        _forward_to_text_config(cfg.hf_config)
        return _tiny_lm(cfg.hf_text_config.tie_word_embeddings)

    pair.loader.create_model = lambda *a: construct(pair.config)
    owner, client = pair.start(mode=mode)
    assert owner.cache_key.tie_word_embeddings == (False, True, True, False)
    assert owner.model.lm_head.weight is not owner.model.model.embed_tokens.weight
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", lambda *a: None)
    monkeypatch.setattr(client, "_watch_daemon", lambda: None)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)

    if mode == "zero_copy":
        # CPU socket serialization copies tensors. Reopen each device handle
        # as the same producer storage on both initial mapping and reload.
        request_state = client._request_state

        def shared_state(cache_key, *, is_reload=False):
            state = request_state(cache_key, is_reload=is_reload)
            for name, entry in state.entries.items():
                entry.rebuild = lambda device_index, name=name: owner.model.get_parameter(name).detach()
            return state

        monkeypatch.setattr(client, "_request_state", shared_state)
        copy_tensor = torch.Tensor.copy_
        shared = {p.data_ptr() for p in owner.model.parameters()}

        def private_copy(tensor, *args, **kwargs):
            assert tensor.data_ptr() not in shared, "shared IPC write"
            return copy_tensor(tensor, *args, **kwargs)

    # Two fresh consumers must both negotiate the unmodified request.
    for attempt in range(2):
        cfg = pair.runtime.model_config = copy.deepcopy(request)
        if attempt == 0:
            def fail_after_forward(**kw):
                model = construct(cfg)
                cfg.word_embeddings_untied_by_checkpoint = True
                return model

            monkeypatch.setattr(ipc_loader.native, "initialize_model", fail_after_forward)
            with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
                client.load_model(pair.runtime, cfg)
            assert client._cache_key is None
            assert cfg.hf_text_config.tie_word_embeddings is True
            assert not hasattr(cfg, "word_embeddings_untied_by_checkpoint")

        monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: construct(cfg))
        target = client.load_model(pair.runtime, cfg)
        assert target.lm_head.weight is not target.model.embed_tokens.weight
        assert target._hcu_ipc_layout.tie_word_embeddings == (False, False, False, False)
        before = {name: (p.data_ptr(), p.detach().clone()) for name, p in target.named_parameters()}
        for name, source in owner.model.named_parameters():
            address, value = before[name]
            assert torch.equal(value, source)
            assert (address == source.data_ptr()) == (mode == "zero_copy")
            if mode == "copy":
                with torch.inference_mode():
                    source.add_(1)

        cfg.hf_text_config.tie_word_embeddings = True
        with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
            client.load_weights(target, cfg)
        for name, (address, value) in before.items():
            assert target.get_parameter(name).data_ptr() == address
            assert torch.equal(target.get_parameter(name), value)

        cfg.hf_text_config.tie_word_embeddings = False
        with monkeypatch.context() as patch:
            if mode == "zero_copy":
                patch.setattr(torch.Tensor, "copy_", private_copy)
            client.load_weights(target, cfg)
        for name, (address, value) in before.items():
            assert target.get_parameter(name).data_ptr() == address
            expected = value if mode == "zero_copy" else value + 1
            assert torch.equal(target.get_parameter(name), expected)
            assert torch.equal(owner.model.get_parameter(name), expected)

    # A different original request is not interchangeable, even if its
    # constructor would have produced the same layout.
    cfg.hf_text_config.tie_word_embeddings = False
    with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
        client.load_model(pair.runtime, cfg)
    cfg.hf_text_config.tie_word_embeddings = True
    monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: _tiny_lm(False))
    with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
        client.load_model(pair.runtime, cfg)


@pytest.mark.parametrize("case", ["plain", "distinct", "checkpoint", "missing", "post_load"])
def test_qwen3_vl_moe_rejects_other_embedding_changes(pair, tmp_path, case):
    from hcu_vllm_das.qwen3_vl_tie_embeddings import _forward_to_text_config

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    cfg = pair.config
    _qwen3_vl_moe_config(cfg)
    if case == "plain":
        cfg.hf_config.model_type = "qwen3_moe"
        cfg.hf_config.architectures = ["Qwen3MoeForCausalLM"]
    elif case == "distinct":
        cfg.hf_text_config = copy.deepcopy(cfg.hf_config.text_config)
    elif case == "checkpoint":
        cfg.word_embeddings_untied_by_checkpoint = True
    elif case == "post_load":
        pair.loader.load_weights = lambda *a: setattr(cfg.hf_text_config, "tie_word_embeddings", True)
    if case != "missing":
        pair.loader.create_model = lambda *a: _forward_to_text_config(cfg.hf_config) or _tiny_lm(False)
    with pytest.raises(RuntimeError, match="Embedding sharing changed"):
        pair.start()
    assert cfg.hf_config.text_config.tie_word_embeddings is True


@pytest.mark.parametrize("explicit", [False, True])
def test_qwen3_vl_moe_failed_load_restores_checkpoint_flag(pair, tmp_path, explicit):
    from hcu_vllm_das.qwen3_vl_tie_embeddings import _forward_to_text_config

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    cfg = pair.config
    _qwen3_vl_moe_config(cfg)
    if explicit:
        cfg.word_embeddings_untied_by_checkpoint = False
    pair.loader.create_model = lambda *a: _forward_to_text_config(cfg.hf_config) or _tiny_lm(False)
    pair.loader.load_weights = lambda *a: setattr(cfg, "word_embeddings_untied_by_checkpoint", True)
    with pytest.raises(RuntimeError, match="Embedding sharing changed"):
        pair.start()
    assert hasattr(cfg, "word_embeddings_untied_by_checkpoint") is explicit
    assert getattr(cfg, "word_embeddings_untied_by_checkpoint", False) is False
    assert cfg.hf_text_config.tie_word_embeddings is True

    pair.loader.load_weights = lambda *a: None
    owner, _ = pair.start()
    assert owner.cache_key.tie_word_embeddings == (False, True, True, False)
    assert cfg.hf_text_config.tie_word_embeddings is False


@pytest.mark.parametrize("field", ["hf_text_config", "text_config", "checkpoint"])
def test_effective_text_layout_is_in_key(pair, tmp_path, field):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    pair.config.hf_config.text_config = NS(tie_word_embeddings=False)
    pair.config.hf_text_config.tie_word_embeddings = False
    owner, client = pair.start()
    if field == "checkpoint":
        pair.config.word_embeddings_untied_by_checkpoint = True
    elif field == "text_config":
        pair.config.hf_config.text_config.tie_word_embeddings = True
    else:
        pair.config.hf_text_config.tie_word_embeddings = True
    with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("producer", [True, False])
def test_alias_mismatch_before_reload_or_mapping(pair, tmp_path, monkeypatch, producer):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    pair.loader.create_model = lambda *a: _tiny_lm(producer)
    owner, client = pair.start()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: _tiny_lm(not producer))
    monkeypatch.setattr(ipc_loader.native, "get_current_vllm_config", lambda: pair.runtime)
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config", lambda: pair.runtime)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    target = _tiny_lm(not producer)
    original = copy.deepcopy(target.state_dict())
    with pytest.raises(CacheConfigMismatchError, match="aliases differ"):
        client.load_weights(target, pair.config)
    torch.testing.assert_close(target.state_dict(), original)
    with pytest.raises(CacheConfigMismatchError, match="aliases differ"):
        client.load_model(pair.runtime, pair.config)


def test_initial_mapping_allows_checkpoint_retie():
    key = "model.embed_tokens.weight"
    state = NS(entries={key: object()}, aliases={"lm_head.weight": key})
    config = NS(word_embeddings_untied_by_checkpoint=True)
    ipc_loader._check_embedding_aliases(_tiny_lm(False), state, config, initial=True)
    with pytest.raises(CacheConfigMismatchError):
        ipc_loader._check_embedding_aliases(_tiny_lm(False), state, config)


@pytest.mark.parametrize("cached", [False, True])
def test_reload_checks_original_embedding_layout(pair, tmp_path, monkeypatch, cached):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    pair.config.hf_config.tie_word_embeddings = False
    owner, client = pair.start()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: torch.nn.Module())
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", lambda *a: None)
    monkeypatch.setattr(client, "_send_release", lambda: None)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    target = client.load_model(pair.runtime, pair.config)
    pair.config.hf_config.tie_word_embeddings = True
    if not cached:
        _, client = pair.start()
    with pytest.raises(CacheConfigMismatchError, match="tie_word_embeddings"):
        client.load_weights(target, pair.config)


@pytest.fixture
def linear_ipc(pair, monkeypatch):
    """Real Core linear layer loading and forward with a CPU GEMM and TP=1."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)

    def cpu_gemm(layer, x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias)

    monkeypatch.setattr(linear, "dispatch_unquantized_gemm", lambda backend: cpu_gemm)
    # The socket peers have independent configurations in production.
    start = pair.start

    def start_pair(**kwargs):
        owner, client = start(**kwargs)
        owner.model_config = copy.deepcopy(owner.model_config)
        return owner, client

    monkeypatch.setattr(pair, "start", start_pair)

    def setup(create, load):
        def disk(config):
            model = create(config)
            load(model, config)
            return model

        pair.loader.create_model = lambda runtime, config: create(config)
        pair.loader.load_weights = load
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        for module in (ipc_loader, ipc_loader.native):
            monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
        monkeypatch.setattr(ipc_loader.native, "initialize_model", lambda **kw: create(kw["model_config"]))
        monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", lambda *a: None)
        monkeypatch.setattr(DefaultModelLoader, "load_model", lambda *a, **kw: disk(pair.config))
        monkeypatch.setattr(ipc_loader.IpcModelLoader, "_watch_daemon", lambda self: None)
        monkeypatch.setattr(ipc_loader.IpcModelLoader, "_send_release", lambda self: None)
        return disk

    return setup


@pytest.fixture
def qkv(linear_ipc, tmp_path):
    from vllm.model_executor.layers import linear

    path = tmp_path / "model.bin"
    weights = {}
    for i, shard in enumerate("qkv"):
        weights[f"{shard}_proj.weight"] = torch.zeros(2, 2)
        weights[f"{shard}_proj.bias"] = torch.arange(1., 3.) + i * 2
    torch.save(weights, path)

    def create(config):
        model = torch.nn.Module()
        model.self_attn = torch.nn.Module()
        model.self_attn.qkv_proj = linear.QKVParallelLinear(
            2, 2, 1, bias=config.hf_text_config.attention_bias, disable_tp=True,
        )
        return model

    def load(model, config):
        shards = []
        for name, tensor in torch.load(path, weights_only=True).items():
            tensor.shard_id = name[0]
            shards.append((name.split(".")[-1], tensor))
        list(model.self_attn.qkv_proj.load_weights(shards))

    return linear_ipc(create, load)


@pytest.fixture
def mlp(linear_ipc, tmp_path):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear

    path = tmp_path / "model.bin"
    torch.save({
        "gate_up_proj.weight": torch.zeros(4, 2),
        "gate_up_proj.bias": torch.zeros(4),
        "down_proj.weight": torch.zeros(2, 2),
        "down_proj.bias": torch.tensor([3., 4.]),
    }, path)

    def create(config):
        model = torch.nn.Module()
        bias = config.hf_text_config.mlp_bias
        model.gate_up_proj = MergedColumnParallelLinear(2, [2, 2], bias=bias, disable_tp=True)
        model.down_proj = RowParallelLinear(2, 2, bias=bias, disable_tp=True)
        return model

    def load(model, config):
        for name, tensor in torch.load(path, weights_only=True).items():
            layer, attr = name.split(".")
            param = getattr(getattr(model, layer), attr)
            if param is not None:
                param.weight_loader(param, tensor)

    return linear_ipc(create, load)


def _mlp_output(model):
    gate, up = model.gate_up_proj(torch.tensor([[1., 0.]]))[0].chunk(2, dim=-1)
    return model.down_proj(torch.nn.functional.silu(gate) * up)[0]


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("consumer", [False, True])
def test_mlp_bias_layout(pair, mlp, monkeypatch, mode, fallback, producer, consumer):
    pair.config.hf_text_config.mlp_bias = producer
    owner, client = pair.start(mode=mode, fallback=fallback)
    pair.config.hf_text_config.mlp_bias = consumer
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or export(model))
    if producer != consumer and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="mlp_bias"):
            client.load_model(pair.runtime, pair.config)
        assert not exports
        return
    model = client.load_model(pair.runtime, pair.config)
    expected = _mlp_output(mlp(pair.config))
    torch.testing.assert_close(expected, torch.tensor([[3., 4.]]) if consumer else torch.zeros(1, 2))
    torch.testing.assert_close(_mlp_output(model), expected)
    assert bool(exports) == (producer == consumer)
    assert (client._cache_key == owner.cache_key) == (producer == consumer)
    if producer == consumer:
        client.load_weights(model, pair.config)
        torch.testing.assert_close(_mlp_output(model), expected)


@pytest.mark.parametrize("layer_name", ["gate_up_proj", "down_proj"])
@pytest.mark.parametrize("enabled", [False, True])
def test_mlp_bias_entries_before_writes(pair, mlp, layer_name, enabled):
    pair.config.hf_text_config.mlp_bias = enabled
    owner, client = pair.start()
    target = client.load_model(pair.runtime, pair.config)
    with torch.no_grad():
        target.gate_up_proj.weight.fill_(9)
    before = copy.deepcopy(target.state_dict())
    layer = getattr(owner.model, layer_name)
    layer.bias = None if enabled else torch.nn.Parameter(torch.ones(layer.output_size))
    with pytest.raises(CacheConfigMismatchError, match=layer_name):
        client.load_weights(target, pair.config)
    torch.testing.assert_close(target.state_dict(), before)
    with pytest.raises(CacheConfigMismatchError, match=layer_name):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("cached", [False, True])
def test_mlp_bias_reload_change(pair, mlp, cached):
    pair.config.hf_text_config.mlp_bias = True
    _, client = pair.start()
    model = client.load_model(pair.runtime, pair.config)
    before = copy.deepcopy(model.state_dict())
    pair.config.hf_text_config.mlp_bias = False
    if not cached:
        _, client = pair.start()
    with pytest.raises(CacheConfigMismatchError, match="mlp_bias"):
        client.load_weights(model, pair.config)
    torch.testing.assert_close(model.state_dict(), before)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("consumer", [False, True])
def test_attention_bias_layout(pair, qkv, monkeypatch, mode, fallback, producer, consumer):
    pair.config.hf_text_config.attention_bias = producer
    owner, client = pair.start(mode=mode, fallback=fallback)
    pair.config.hf_text_config.attention_bias = consumer
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or export(model))
    if producer != consumer and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="attention_bias"):
            client.load_model(pair.runtime, pair.config)
        assert not exports
        return

    model = client.load_model(pair.runtime, pair.config)
    x = torch.ones(1, 2)
    expected = qkv(pair.config).self_attn.qkv_proj(x)[0]
    reference = torch.arange(1., 7.).view(1, 6) if consumer else torch.zeros(1, 6)
    torch.testing.assert_close(expected, reference)
    torch.testing.assert_close(model.self_attn.qkv_proj(x)[0], expected)
    assert (model.self_attn.qkv_proj.bias is not None) == consumer
    assert bool(exports) == (producer == consumer)
    if producer == consumer:
        assert client._cache_key == owner.cache_key
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(9)
        client.load_weights(model, pair.config)
        torch.testing.assert_close(model.self_attn.qkv_proj(x)[0], expected)
    else:
        assert client._cache_key is None


@pytest.mark.parametrize("field", ["attention_bias", "qkv_bias", "bias", "mlp_bias", "mlp_fc1_bias", "out_proj_bias"])
@pytest.mark.parametrize("source", ["hf_config", "text_config", "nested_dict"])
def test_linear_bias_overrides(pair, qkv, field, source):
    pair.config.hf_text_config.attention_bias = True
    pair.config.hf_config.text_config = NS()
    config = pair.config.hf_config if source == "hf_config" else pair.config.hf_config.text_config
    _, client = pair.start()
    if source == "nested_dict":
        pair.config.hf_config.text_config = {field: False}
    else:
        setattr(config, field, False)
    with pytest.raises(CacheConfigMismatchError, match=field):
        client.load_model(pair.runtime, pair.config)


def test_attention_bias_changes_during_preload(pair, qkv):
    pair.config.hf_text_config.attention_bias = False

    def change_bias(model, config):
        config.hf_text_config.attention_bias = True

    pair.loader.load_weights = change_bias
    with pytest.raises(RuntimeError, match="attention_bias"):
        pair.start()


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("change", ["before", "during", "none"])
def test_attention_bias_reload(pair, qkv, monkeypatch, cached, change):
    text = pair.config.hf_text_config
    text.attention_bias = True
    owner, client = pair.start()
    model = client.load_model(pair.runtime, pair.config)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(9)
    before = copy.deepcopy(model.state_dict())
    if change == "before":
        text.attention_bias = False
    if not cached:
        # Match the daemon to the new config, but retain the original target.
        owner, client = pair.start()
    if change == "during":
        handle = owner._handle_get_state

        def change_config(conn, request):
            text.attention_bias = False
            handle(conn, request)

        monkeypatch.setattr(owner, "_handle_get_state", change_config)
    if change == "none":
        client.load_weights(model, pair.config)
        torch.testing.assert_close(model.state_dict(), qkv(pair.config).state_dict())
    else:
        with pytest.raises(CacheConfigMismatchError, match="attention_bias"):
            client.load_weights(model, pair.config)
        torch.testing.assert_close(model.state_dict(), before)


@pytest.mark.parametrize("bias", [False, True])
def test_attention_bias_inconsistent_entries(pair, qkv, bias):
    pair.config.hf_text_config.attention_bias = bias
    owner, client = pair.start()
    target = qkv(pair.config)
    with torch.no_grad():
        target.self_attn.qkv_proj.weight.fill_(9)
    before = copy.deepcopy(target.state_dict())
    # Simulate a post-load transformation changing the actual exported layout.
    layer = owner.model.self_attn.qkv_proj
    layer.bias = None if bias else torch.nn.Parameter(torch.ones(6))
    with pytest.raises(CacheConfigMismatchError, match="qkv_proj.bias"):
        client.load_weights(target, pair.config)
    torch.testing.assert_close(target.state_dict(), before)
    with pytest.raises(CacheConfigMismatchError, match="qkv_proj.bias"):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("legacy", [daemon, ipc_loader])
@pytest.mark.parametrize("fallback", [False, True])
def test_attention_bias_rejects_legacy_protocol(pair, qkv, monkeypatch, legacy, fallback):
    pair.config.hf_text_config.attention_bias = True
    _, client = pair.start(fallback=fallback)
    monkeypatch.setattr(legacy, "GET_STATE", "hcu_get_state_v11")
    if fallback:
        model = client.load_model(pair.runtime, pair.config)
        torch.testing.assert_close(model.state_dict(), qkv(pair.config).state_dict())
        assert client._cache_key is None
    else:
        with pytest.raises(CacheConfigMismatchError, match="does not support strict IPC"):
            client.load_model(pair.runtime, pair.config)


def test_attention_bias_changed_before_export(pair, qkv, monkeypatch):
    pair.config.hf_text_config.attention_bias = False
    owner, client = pair.start()
    owner.model_config.hf_text_config.attention_bias = True
    exports = []
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or ({}, {}))
    with pytest.raises(CacheConfigMismatchError, match="attention_bias"):
        client.load_model(pair.runtime, pair.config)
    assert not exports


@pytest.mark.parametrize("fallback", [False, True])
def test_attention_bias_changed_before_mapping(pair, qkv, monkeypatch, fallback):
    pair.config.hf_text_config.attention_bias = False
    _, client = pair.start(fallback=fallback)
    initialize = ipc_loader.native.initialize_model

    def change_bias(**kwargs):
        kwargs["model_config"].hf_text_config.attention_bias = True
        return initialize(**kwargs)

    monkeypatch.setattr(ipc_loader.native, "initialize_model", change_bias)
    if fallback:
        model = client.load_model(pair.runtime, pair.config)
        torch.testing.assert_close(model.state_dict(), qkv(pair.config).state_dict())
        assert client._cache_key is None
    else:
        with pytest.raises(CacheConfigMismatchError, match="attention_bias"):
            client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("flag", [None, False, True])
def test_vision_bias_missing_is_distinct(pair, qkv, flag):
    pair.config.hf_text_config.attention_bias = False
    pair.config.hf_config.vision_config = {"projector_bias": flag}
    _, client = pair.start()
    pair.config.hf_config.vision_config = {}
    with pytest.raises(CacheConfigMismatchError, match="projector_bias"):
        client.load_model(pair.runtime, pair.config)


def test_linear_bias_alias_validation():
    layer = torch.nn.Linear(2, 2)
    state = NS(aliases={"bias": "shared.bias"}, entries={"shared.bias": NS(kind="param")})
    ipc_loader._check_linear_layout(layer, state)
    state.entries["bias"] = NS(kind="param")
    with pytest.raises(CacheConfigMismatchError, match="bias"):
        ipc_loader._check_linear_layout(layer, state)
    state.entries.clear()
    with pytest.raises(CacheConfigMismatchError, match="bias"):
        ipc_loader._check_linear_layout(layer, state)


@pytest.fixture
def rotary(monkeypatch):
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import rotary_embedding

    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    with set_current_vllm_config(VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )):
        yield rotary_embedding


@pytest.fixture
def rope_model(pair, linear_ipc, tmp_path, rotary, monkeypatch, request):
    from vllm.model_executor.layers import linear
    from vllm.model_executor.models import qwen2, qwen3

    family = qwen3 if getattr(request, "param", None) == "qwen3" else qwen2
    monkeypatch.setattr(family, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(family, "Attention", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(family, "RowParallelLinear", lambda *a, **kw: torch.nn.Identity())

    path = tmp_path / "model.bin"
    text = pair.config.hf_text_config
    text.hidden_size = 1536
    text.max_position_embeddings = 128
    text.num_attention_heads, text.num_key_value_heads = 12, 2
    # Qwen2 layouts 12/2 and 24/4 have the same packed QKV width.
    torch.save({"weight": torch.zeros(2048, 1536), "bias": torch.linspace(0, 1, 2048)}, path)

    def create(config):
        cfg = config.hf_text_config
        args = (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
                getattr(cfg, "rope_parameters", None), cfg.max_position_embeddings)
        if family is qwen3:
            return qwen3.Qwen3Attention(*args, qkv_bias=True)
        return qwen2.Qwen2Attention(*args)

    def load(model, config):
        for name, tensor in torch.load(path, weights_only=True).items():
            param = getattr(model.qkv_proj, name)
            param.weight_loader(param, tensor)

    disk = linear_ipc(create, load)

    def start(**kwargs):
        owner, client = pair.start(**kwargs)
        # In production the producer has a separate process-local cache.
        rotary._ROPE_DICT.clear()
        return owner, client

    return NS(start=start, disk=disk, path=path)


def _rotate(model):
    qkv = model.qkv_proj(torch.ones(2, 1536))[0]
    q, k, _ = qkv.split((1536, 256, 256), dim=-1)
    return model.rotary_emb.forward_native(torch.tensor([0, 23]), q, k)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("producer", [12, 24])
@pytest.mark.parametrize("consumer", [12, 24])
def test_qwen2_head_layout(pair, rope_model, monkeypatch, mode, fallback, producer, consumer):
    text = pair.config.hf_text_config
    text.num_attention_heads, text.num_key_value_heads = producer, producer // 6
    owner, client = rope_model.start(mode=mode, fallback=fallback)
    text.num_attention_heads, text.num_key_value_heads = consumer, consumer // 6
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or export(model))
    if producer != consumer and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
            client.load_model(pair.runtime, pair.config)
        assert not exports
        return
    model = client.load_model(pair.runtime, pair.config)
    assert bool(exports) == (producer == consumer)
    assert (client._cache_key == owner.cache_key) == (producer == consumer)
    assert model.rotary_emb.cos_sin_cache.shape == (128, 1536 // consumer)
    expected = _rotate(rope_model.disk(pair.config))
    torch.testing.assert_close(_rotate(model), expected)
    if producer == consumer:
        client.load_weights(model, pair.config)
        torch.testing.assert_close(_rotate(model), expected)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("trigger", ["checkpoint", "bias", "constructor", "postprocess"])
@pytest.mark.parametrize("rope_model", ["qwen2", "qwen3"], indirect=True)
def test_rope_disk_retry(pair, rope_model, rotary, monkeypatch, mode, trigger):
    expected = _rotate(rope_model.disk(pair.config))
    owner, client = rope_model.start(mode=mode, fallback=True)
    unrelated = rotary.get_rope(16, 32)
    before = rotary._ROPE_DICT
    attempts = []
    initialize = ipc_loader.native.initialize_model

    def build(**kwargs):
        model = initialize(**kwargs)
        attempts.append(model.rotary_emb)
        if trigger == "constructor":
            raise RuntimeError("failure during meta construction")
        if trigger == "checkpoint":
            path = rope_model.path
            with torch.device("cpu"):
                weights = torch.load(path, weights_only=True)
                torch.save(weights, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
        return model

    monkeypatch.setattr(ipc_loader.native, "initialize_model", build)
    if trigger == "bias":
        owner.model.qkv_proj.bias = None
    elif trigger == "postprocess":
        def fail(*args):
            raise RuntimeError("failure after mapping")
        monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", fail)
    model = client.load_model(pair.runtime, pair.config)
    assert client._cache_key is None
    assert rotary._ROPE_DICT is before
    assert rotary.get_rope(16, 32) is unrelated
    assert not model.rotary_emb.cos_sin_cache.is_meta
    torch.testing.assert_close(_rotate(model), expected)
    assert model.rotary_emb is not attempts[0]


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("defect", ["missing", "width", "extra", "wrong_alias"])
def test_rope_preflight_before_mapping_and_reload(pair, rope_model, mode, defect):
    owner, client = rope_model.start(mode=mode)
    model = client.load_model(pair.runtime, pair.config)
    with torch.no_grad():
        model.qkv_proj.bias.fill_(7)
    before = model.qkv_proj.bias.detach().clone()
    rope = owner.model.rotary_emb
    if defect == "missing":
        del rope.cos_sin_cache
    elif defect == "width":
        rope.cos_sin_cache = rope.cos_sin_cache[:, :64]
    elif defect == "extra":
        rope.register_buffer("cos_sin_q_cache", torch.ones(128, 64), persistent=False)
    else:
        owner.model.register_buffer("unrelated", rope.cos_sin_cache)
    with pytest.raises(CacheConfigMismatchError, match="RoPE"):
        client.load_weights(model, pair.config)
    torch.testing.assert_close(model.qkv_proj.bias, before)
    with pytest.raises(CacheConfigMismatchError, match="RoPE"):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("change", ["heads", "theta", "during_reload"])
def test_rope_reload_drift(pair, rope_model, monkeypatch, cached, change):
    text = pair.config.hf_text_config
    text.rope_parameters = {"rope_theta": 10000}
    owner, client = rope_model.start()
    model = client.load_model(pair.runtime, pair.config)
    with torch.no_grad():
        model.qkv_proj.bias.fill_(7)
    before = model.qkv_proj.bias.detach().clone()
    if change == "heads":
        text.num_attention_heads, text.num_key_value_heads = 24, 4
    elif change == "theta":
        text.rope_parameters["rope_theta"] = 20000
    if not cached:
        owner, client = rope_model.start()
    if change == "during_reload":
        handle = owner._handle_get_state

        def respond(conn, request):
            text.rope_parameters["rope_theta"] = 30000
            handle(conn, request)

        monkeypatch.setattr(owner, "_handle_get_state", respond)
    with pytest.raises(CacheConfigMismatchError, match="attention_layout|RoPE"):
        client.load_weights(model, pair.config)
    torch.testing.assert_close(model.qkv_proj.bias, before)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("failure", [False, True])
def test_rope_same_key_is_private_even_without_fallback(pair, rope_model, rotary, mode, failure):
    owner, client = rope_model.start(mode=mode)
    prior = rotary.get_rope(128, 128)
    saved = prior.cos_sin_cache
    if failure:
        owner.model.qkv_proj.bias = None
        with pytest.raises(CacheConfigMismatchError, match="bias"):
            client.load_model(pair.runtime, pair.config)
    else:
        model = client.load_model(pair.runtime, pair.config)
        assert model.rotary_emb is not prior
        assert model.rotary_emb.cos_sin_cache is not saved
    assert rotary.get_rope(128, 128) is prior
    assert prior.cos_sin_cache is saved


def test_rope_cache_nested_and_unrelated_thread(rotary):
    from concurrent.futures import ThreadPoolExecutor

    original = rotary._ROPE_DICT
    existing = rotary.get_rope(128, 128)

    def other():
        assert rotary.get_rope(128, 128) is existing
        return rotary.get_rope(64, 128)

    with ipc_loader._isolated_rope_cache():
        private = rotary.get_rope(128, 128)
        assert private is not existing
        with ipc_loader._isolated_rope_cache():
            assert rotary.get_rope(128, 128) is not private
        assert rotary.get_rope(128, 128) is private
        with ThreadPoolExecutor(max_workers=1) as pool:
            concurrent = pool.submit(other).result(timeout=10)
    assert rotary._ROPE_DICT is original
    assert rotary.get_rope(64, 128) is concurrent
    assert rotary.get_rope(128, 128) is existing


@pytest.mark.parametrize("field", [
    "hidden_size", "head_dim", "qk_rope_head_dim", "partial_rotary_factor",
    "num_key_value_heads", "linear_key_head_dim", "global_head_dim",
    "swa_num_attention_heads", "swa_head_dim", "rope_theta",
])
@pytest.mark.parametrize("scope", ["text", "nested", "vision"])
def test_attention_layout_fields(pair, field, scope):
    from hcu_vllm_das.strict_preload.protocol import attention_layout

    prior = attention_layout(pair.config)
    if scope == "text":
        setattr(pair.config.hf_text_config, field, 4)
    else:
        name = "text_config" if scope == "nested" else "vision_config"
        setattr(pair.config.hf_config, name, {field: 4})
    assert attention_layout(pair.config) != prior


@pytest.mark.parametrize("cached", [False, True])
def test_rope_normalized_during_construction(pair, rope_model, monkeypatch, cached):
    text = pair.config.hf_text_config
    create = pair.loader.create_model

    def normalize(runtime, config):
        config.hf_text_config.rope_parameters = {"partial_rotary_factor": 0.5}
        return create(runtime, config)

    pair.loader.create_model = normalize
    monkeypatch.setattr(ipc_loader.native, "initialize_model",
                        lambda **kw: normalize(pair.runtime, kw["model_config"]))
    _, client = rope_model.start()
    text.rope_parameters = None
    model = client.load_model(pair.runtime, pair.config)
    assert model.rotary_emb.cos_sin_cache.shape == (128, 64)
    if not cached:
        # The fresh loader sees normalized parameters. The original daemon
        # still has the pre-construction key, plus its loaded fingerprint.
        fresh = ipc_loader.IpcModelLoader(client.load_config)
        monkeypatch.setattr(fresh, "_connect", client._connect)
        client = fresh
    client.load_weights(model, pair.config)
    torch.testing.assert_close(_rotate(model), _rotate(rope_model.disk(pair.config)))


def test_rope_table_aliases_must_agree(pair, rotary):
    from hcu_vllm_das.strict_preload.protocol import WeightCacheState

    def shared():
        model = torch.nn.Module()
        model.first = model.second = rotary.get_rope(64, 128)
        return model

    source = shared()
    with ipc_loader._isolated_rope_cache():
        target = shared()
    rope_hash = ipc_loader.hash_rope_parameters(pair.config)

    def check():
        entries, aliases = daemon.export_entries(source)
        state = WeightCacheState(entries, aliases, {}, loaded_rope_hash=rope_hash)
        ipc_loader._check_rotary_buffers(target, state, pair.config)

    check()
    source.second = copy.deepcopy(source.first)
    with pytest.raises(CacheConfigMismatchError, match="RoPE"):
        check()


@pytest.fixture(params=["qwen35", "gemma3"])
def attention_pair(request, pair, linear_ipc, rotary, tmp_path, monkeypatch):
    """Real Core QKV projections and rotary math, without the attention backend."""
    from vllm.model_executor.layers import linear
    from vllm.model_executor.models import gemma3, qwen3_next

    qwen = request.param == "qwen35"
    family = qwen3_next if qwen else gemma3
    monkeypatch.setattr(family, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(family, "Attention", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(family, "RowParallelLinear", lambda *a, **kw: torch.nn.Identity())
    norm = "Qwen3NextRMSNorm" if qwen else "GemmaRMSNorm"
    monkeypatch.setattr(family, norm, lambda *a, **kw: torch.nn.Identity())

    text = pair.config.hf_text_config
    text.hidden_size, text.num_attention_heads, text.num_key_value_heads = 16, 2, 1
    text.head_dim, text.max_position_embeddings, text.rms_norm_eps = 8, 128, 1e-6
    text.attention_bias, text.sliding_window, text.query_pre_attn_scalar = False, 64, 8
    text.rope_parameters = {} if qwen else {
        "sliding_attention": {"rope_theta": 10000},
        "full_attention": {"rope_theta": 1000000},
    }
    path = tmp_path / "model.bin"
    torch.save({k: torch.linspace(0, 1, n * 16).reshape(n, 16)
                for k, n in zip("qkv", (32, 8, 8))}, path)

    def select(option):
        if qwen:
            text.attn_output_gate = option
        else:
            order = ["sliding_attention", "full_attention"]
            text.layer_types = order if option else order[::-1]

    def create(config):
        cfg = config.hf_text_config
        if qwen:
            return qwen3_next.Qwen3NextAttention(cfg, prefix="layers.0.self_attn")
        return torch.nn.ModuleList([
            gemma3.Gemma3Attention(cfg, 16, 2, 1, 8, 128, prefix=f"layers.{i}.self_attn")
            for i in range(2)
        ])

    def load(model, config):
        weights = torch.load(path, weights_only=True)
        for layer in ([model] if qwen else model):
            param = layer.qkv_proj.weight
            for shard, data in weights.items():
                param.weight_loader(param, data, shard)

    disk = linear_ipc(create, load)

    def start(**kwargs):
        owner, client = pair.start(**kwargs)
        rotary._ROPE_DICT.clear()
        return owner, client

    def forward(model):
        positions = torch.tensor([0, 23])
        if qwen:
            qkv = model.qkv_proj(torch.ones(2, 16))[0]
            return model._project_qkv_gate(qkv, positions)
        return tuple(layer.rotary_emb.forward_native(
            positions, torch.ones(2, 16), torch.ones(2, 8),
        )[0] for layer in model)

    return NS(qwen=qwen, select=select, start=start, disk=disk, forward=forward)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("consumer", [False, True])
def test_attention_routing(pair, attention_pair, monkeypatch, mode, fallback, producer, consumer):
    case = attention_pair
    case.select(producer)
    owner, client = case.start(mode=mode, fallback=fallback)
    case.select(consumer)
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda model: exports.append(model) or export(model))
    if producer != consumer and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
            client.load_model(pair.runtime, pair.config)
        assert not exports
        return
    model = client.load_model(pair.runtime, pair.config)
    reference = case.forward(case.disk(pair.config))
    torch.testing.assert_close(case.forward(model), reference)
    assert bool(exports) == (producer == consumer)
    assert (client._cache_key == owner.cache_key) == (producer == consumer)
    if producer == consumer:
        client.load_weights(model, pair.config)
        torch.testing.assert_close(case.forward(model), reference)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("change", ["cached", "fresh", "during", "module"])
def test_attention_routing_reload_is_atomic(pair, attention_pair, monkeypatch, mode, change):
    case = attention_pair
    case.select(True)
    owner, client = case.start(mode=mode)
    model = client.load_model(pair.runtime, pair.config)
    if change == "module":
        # Even a matching config must not authorize incompatible actual tensors.
        if case.qwen:
            owner.model.qkv_proj.weight = torch.nn.Parameter(torch.ones(32, 16))
        else:
            a, b = owner.model
            a.rotary_emb, b.rotary_emb = b.rotary_emb, a.rotary_emb
        with pytest.raises(CacheConfigMismatchError, match="qkv_proj.weight|RoPE"):
            client.load_model(pair.runtime, pair.config)
    elif change == "during":
        handle = owner._handle_get_state

        def respond(conn, request):
            case.select(False)
            handle(conn, request)

        monkeypatch.setattr(owner, "_handle_get_state", respond)
    else:
        case.select(False)
        if change == "fresh":
            _, client = case.start(mode=mode)

    tensors = [*model.parameters(), *model.buffers()]
    with torch.no_grad():
        for tensor in tensors:
            tensor.fill_(7)
    before = [tensor.detach().clone() for tensor in tensors]
    with pytest.raises(CacheConfigMismatchError, match="attention_layout|qkv_proj.weight|RoPE"):
        client.load_weights(model, pair.config)
    torch.testing.assert_close([*model.parameters(), *model.buffers()], before)


@pytest.mark.parametrize("scope", ["text", "nested", "model", "vision"])
def test_attention_routing_defaults_and_order(pair, scope):
    from hcu_vllm_das.strict_preload.protocol import attention_layout

    config = pair.config
    values = {}
    if scope == "text":
        config.hf_text_config = values
    elif scope == "model":
        config.hf_config = values
    else:
        setattr(config.hf_config, "text_config" if scope == "nested" else "vision_config", values)
    missing = attention_layout(config)
    values["attn_output_gate"] = True
    assert attention_layout(config) == missing
    values["attn_output_gate"] = False
    assert attention_layout(config) != missing
    for field in ("layer_types", "mtp_layer_types", "mlp_layer_types", "sliding_windows",
                  "hybrid_layer_ids", "partial_rotary_factors"):
        values[field] = [1, 2, 1, 2]
        prior = attention_layout(config)
        values[field].reverse()
        assert attention_layout(config) != prior


@pytest.mark.parametrize("same", [True, False])
def test_draft_inherited_layer_types(pair, qkv, monkeypatch, same):
    # Mirror EagleCohere's use of absolute layer indices in a small CPU model.
    text = pair.config.hf_text_config
    text.attention_bias = False
    text.layer_types = ["full_attention"]
    pair.runtime.speculative_config = NS(draft_model_config=pair.config)
    create = pair.loader.create_model
    prefix = ["sliding_attention"]

    def inherit(runtime, config):
        cfg = config.hf_text_config
        cfg.layer_types = prefix + cfg.layer_types
        return create(runtime, config)

    pair.loader.create_model = inherit
    monkeypatch.setattr(ipc_loader.native, "initialize_model",
                        lambda **kw: inherit(pair.runtime, kw["model_config"]))
    _, client = pair.start(draft=True)
    text.layer_types = ["full_attention"]
    if not same:
        prefix[:] = ["full_attention"]
        with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
            client.load_model(pair.runtime, pair.config)
        assert text.layer_types == ["full_attention"]
        return
    model = client.load_model(pair.runtime, pair.config)
    client.load_weights(model, pair.config)
    text.layer_types.reverse()
    with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
        client.load_weights(model, pair.config)


@pytest.fixture
def cohere_draft(pair, tmp_path, linear_ipc, rotary, monkeypatch):
    from transformers import Cohere2Config
    from vllm.config import CompilationMode, get_current_vllm_config
    from vllm.model_executor.layers import linear
    from vllm.model_executor.models import cohere_eagle, commandr
    from vllm.transformers_utils.configs.eagle import EAGLEConfig

    # Keep the real EAGLE prefix construction, absolute indices, projection
    # and RoPE. Return the Q sent to the backend so rotation is observable.
    class Query(torch.nn.Module):
        def forward(self, q, k, v):
            return q

    class Output(torch.nn.Module):
        def forward(self, x):
            return x, None

    def unused(*args, **kwargs):
        return torch.nn.Identity()

    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(commandr, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(commandr, "Attention", lambda *a, **kw: Query())
    monkeypatch.setattr(commandr, "RowParallelLinear", lambda *a, **kw: Output())
    monkeypatch.setattr(commandr, "CohereMLP", unused)
    monkeypatch.setattr(commandr, "select_norm_impl", lambda cfg: (unused, 1e-6))
    for name in ("VocabParallelEmbedding", "ReplicatedLinear", "LayerNorm"):
        monkeypatch.setattr(cohere_eagle, name, unused)
    monkeypatch.setattr(cohere_eagle, "get_draft_quant_config", lambda runtime: None)

    text = Cohere2Config(
        architectures=["CohereForCausalLM"], vocab_size=16, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, max_position_embeddings=128, layer_types=["full_attention"],
        sliding_window=64, intermediate_size=32,
    )
    draft = pair.config
    draft.hf_config = EAGLEConfig(model=text)
    draft.hf_text_config = text
    target = NS(layer_types=["full_attention"])
    pair.runtime.model_config = NS(hf_text_config=target, dtype=torch.float32, is_moe=False)
    pair.runtime.speculative_config = NS(draft_model_config=draft)
    pair.runtime.compilation_config = copy.copy(get_current_vllm_config().compilation_config)
    pair.runtime.compilation_config.mode = CompilationMode.NONE
    path = tmp_path / "model.bin"
    torch.save(torch.ones(32, 16) / 16, path)

    def create(config):
        runtime = copy.copy(pair.runtime)
        runtime.speculative_config = NS(draft_model_config=config)
        return cohere_eagle.CohereEagleModel(vllm_config=runtime, start_layer_id=1)

    def load(model, config):
        param = model.layers[0].self_attn.qkv_proj.weight
        param.weight_loader(param, torch.load(path, weights_only=True))

    disk = linear_ipc(create, load)

    def start(**kwargs):
        # The daemon and engine must not share mutable HF configuration.
        pair.runtime.speculative_config = NS(draft_model_config=copy.deepcopy(draft))
        owner, client = pair.start(draft=True, **kwargs)
        pair.runtime.speculative_config = NS(draft_model_config=draft)
        rotary._ROPE_DICT.clear()
        return owner, client

    def run(model):
        attn = model.layers[0].self_attn
        return attn(torch.tensor([0, 23]), torch.ones(2, 16))

    return NS(start=start, disk=disk, target=target, run=run)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("failure", ["layout", "qkv", "constructor", "postprocess", None])
def test_cohere_draft_retry(pair, cohere_draft, monkeypatch, mode, fallback, failure):
    case = cohere_draft
    draft = pair.config
    original = draft.hf_config.layer_types
    if failure != "layout":
        case.target.layer_types = ["sliding_attention"]
    owner, client = case.start(mode=mode, fallback=fallback)
    case.target.layer_types = ["sliding_attention"]
    reference = case.disk(copy.deepcopy(draft))
    if failure == "qkv":
        proj = owner.model.layers[0].self_attn.qkv_proj
        proj.weight = torch.nn.Parameter(torch.ones(48, 16))
    if failure == "constructor":
        initialize = ipc_loader.native.initialize_model

        def fail(**kwargs):
            initialize(**kwargs)
            raise RuntimeError("constructor failure")

        monkeypatch.setattr(ipc_loader.native, "initialize_model", fail)
    if failure == "postprocess":
        def fail(*args):
            raise RuntimeError("postprocess failure")

        monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", fail)

    if failure and not fallback:
        expected = {
            "layout": "attention_layout", "qkv": "qkv_proj.weight",
            "constructor": "constructor failure", "postprocess": "postprocess failure",
        }
        error = CacheConfigMismatchError if failure in ("layout", "qkv") else RuntimeError
        with pytest.raises(error, match=expected[failure]):
            client.load_model(pair.runtime, draft)
        assert draft.hf_config.layer_types is original
        assert original == ["full_attention"]
        model = case.disk(draft)
    else:
        model = client.load_model(pair.runtime, draft)
        assert (client._cache_key is not None) == (failure is None)
        if failure is None:
            client.load_weights(model, draft)

    assert draft.hf_config.layer_types == reference.config.layer_types == [
        "sliding_attention", "full_attention",
    ]
    assert draft.hf_text_config.layer_types == ["full_attention"]
    assert case.target.layer_types == ["sliding_attention"]
    assert model.layers[0].self_attn.sliding_window is None
    torch.testing.assert_close(case.run(model), case.run(reference))


def test_cohere_retry_after_disk_failure(pair, cohere_draft, monkeypatch):
    draft = pair.config
    original = draft.hf_config.layer_types
    _, client = cohere_draft.start(fallback=True)
    cohere_draft.target.layer_types = ["sliding_attention"]
    disk = DefaultModelLoader.load_model

    def fail(*args, **kwargs):
        disk(*args, **kwargs)
        raise RuntimeError("disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(DefaultModelLoader, "load_model", fail)
        with pytest.raises(RuntimeError, match="disk failure"):
            client.load_model(pair.runtime, draft)
    assert draft.hf_config.layer_types is original
    assert original == ["full_attention"]
    model = client.load_model(pair.runtime, draft)
    assert model.config.layer_types == ["sliding_attention", "full_attention"]
    assert model.layers[0].self_attn.sliding_window is None


@pytest.mark.parametrize("stage", ["construct", "checkpoint", "postprocess", "validate"])
def test_cohere_retry_after_preload_failure(pair, cohere_draft, monkeypatch, stage):
    from functools import partial

    from vllm.model_executor.layers.attention import attention
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        register_layer_for_moe_forward_op,
    )
    from vllm.model_executor.models import commandr

    # Keep the real Attention constructor and both Core registries. Only
    # the backend is stubbed here, since no forward pass is needed.
    runtime = pair.runtime
    runtime.model_config.is_mm_prefix_lm = False
    runtime.load_config = LoadConfig(load_format="auto")
    compilation = runtime.compilation_config
    prior = object()
    layers = compilation.static_forward_context = {"existing": prior}
    moe = compilation.static_all_moe_layers = ["existing"]
    backend = NS(get_name=lambda: "TRITON_ATTN", supports_alibi_sqrt=lambda: False,
                 get_impl_cls=lambda: lambda *a, **kw: NS(supports_quant_query_input=False))
    monkeypatch.setattr(attention, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(commandr, "Attention", partial(attention.Attention, attn_backend=backend))
    original = pair.config.hf_config.layer_types
    cohere_draft.target.layer_types = ["sliding_attention"]
    owner = daemon.WeightCacheDaemon(runtime, 0, 0, "unused", is_draft=True)
    create = pair.loader.create_model

    def build(config, model_config):
        model = create(config, model_config)
        model.layer_name = "experts"
        register_layer_for_moe_forward_op(config, model)
        return model

    def fail(*args):
        assert "layers.1.self_attn.attn" in layers and moe == ["existing", "experts"]
        raise RuntimeError("preload failure")

    pair.loader.create_model = build
    with monkeypatch.context() as patch:
        if stage == "construct":
            def incomplete(*args):
                build(*args)
                fail()

            patch.setattr(pair.loader, "create_model", incomplete)
        elif stage == "checkpoint":
            patch.setattr(pair.loader, "load_weights", fail)
        elif stage == "postprocess":
            patch.setattr(daemon.native, "process_weights_after_loading", fail)
        else:
            patch.setattr(daemon, "hash_rope_parameters", fail)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="preload failure"):
                owner.get_model()
            assert pair.config.hf_config.layer_types is original
            assert original == ["full_attention"]
            assert layers == {"existing": prior}
            assert moe == ["existing"]
    model = owner.get_model()
    assert compilation.static_forward_context is layers
    assert compilation.static_all_moe_layers is moe
    assert layers == {"existing": prior, "layers.1.self_attn.attn": model.layers[0].self_attn.attn,
                      "experts": model}
    assert moe == ["existing", "experts"]
    assert model.config.layer_types == ["sliding_attention", "full_attention"]


def test_preload_does_not_mask_real_moe_name_collision(pair, tmp_path):
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
        register_layer_for_moe_forward_op,
    )

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    prior = object()
    layers, moe = {"existing": prior}, ["existing"]
    pair.runtime.compilation_config = NS(static_forward_context=layers, static_all_moe_layers=moe)

    def create(config, model_config):
        for name in ("new", "existing"):
            register_layer_for_moe_forward_op(config, NS(layer_name=name))

    pair.loader.create_model = create
    with pytest.raises(ValueError, match="Duplicate layer name: existing"):
        pair.start()
    assert layers == {"existing": prior}
    assert moe == ["existing"]


def test_layout_rollback_preserves_shared_containers():
    from hcu_vllm_das.strict_preload.model import rollback_layout_on_error

    layers = ["full_attention"]
    factors = [1, 2]
    rope = {"long_factor": factors}
    text = {"layer_types": layers, "rope_parameters": rope}
    hf = NS(text_config=text, layer_types=layers, rope_scaling=rope)
    config = NS(hf_config=hf, hf_text_config=text)
    with pytest.raises(RuntimeError, match="construction failure"):
        with rollback_layout_on_error(config):
            layers.insert(0, "sliding_attention")
            hf.layer_types = []
            text["mtp_layer_types"] = []
            del hf.rope_scaling
            factors.reverse()
            rope.clear()
            rope["theta"] = 10000
            raise RuntimeError("construction failure")
    assert hf.layer_types is text["layer_types"] is layers
    assert layers == ["full_attention"]
    assert "mtp_layer_types" not in text
    assert hf.rope_scaling is text["rope_parameters"] is rope
    assert rope == {"long_factor": [1, 2]}
    assert rope["long_factor"] is factors


@pytest.fixture
def tables(pair, tmp_path, linear_ipc):
    cfg = pair.config
    cfg.hf_config.vision_config = NS(num_position_embeddings=16)
    cfg.hf_text_config.vocab_size = 128
    cfg.get_vocab_size = lambda: 128
    torch.save({"w": torch.ones(1)}, tmp_path / "model.pt")

    def create(config):
        m = torch.nn.Module()
        m.first = torch.nn.Parameter(torch.zeros(1))
        m.visual = torch.nn.Module()
        m.visual.pos_embed = torch.nn.Embedding(config.hf_config.vision_config.num_position_embeddings, 4)
        size = config.hf_text_config.vocab_size
        m.embed_tokens = torch.nn.Embedding(size, 4)
        m.lm_head = torch.nn.Linear(4, size, bias=False)
        m.register_buffer("lookup", torch.zeros(4), persistent=False)
        return m

    def load(model, config):
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(2)

    return linear_ipc(create, load)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("field", ["vision", "vocab", "effective", "same"])
def test_table_identity(pair, tables, monkeypatch, mode, fallback, field):
    from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native

    cfg = pair.config
    owner, client = pair.start(fmt="pt", mode=mode, fallback=fallback)
    if field == "vision":
        cfg.hf_config.vision_config.num_position_embeddings = 36
    elif field == "vocab":
        cfg.hf_text_config.vocab_size = 256
    elif field == "effective":
        # Different logical sizes can occupy the same padded local shard.
        cfg.get_vocab_size = lambda: 127
    exports = []
    export = daemon.export_entries
    monkeypatch.setattr(daemon, "export_entries", lambda m: exports.append(m) or export(m))
    if field != "same" and not fallback:
        with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
            client.load_model(pair.runtime, cfg)
    else:
        model = client.load_model(pair.runtime, cfg)
        side = 6 if field == "vision" else 4
        result = pos_embed_interpolate_native(
            model.visual.pos_embed.weight, 1, 4, 4, side, 2, torch.float32)
        assert torch.all(result == 2)
        size = cfg.hf_text_config.vocab_size
        assert model.lm_head(model.embed_tokens(torch.tensor([size - 1]))).shape == (1, size)
        assert (client._cache_key is not None) == (field == "same")
    assert bool(exports) == (field == "same")


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("name", ["visual.pos_embed", "lm_head", "embed_tokens", "lookup"])
def test_table_shape_atomic(pair, tables, monkeypatch, mode, cached, name):
    owner, client = pair.start(fmt="pt", mode=mode)
    model = client.load_model(pair.runtime, pair.config)
    model.first.data.fill_(7)
    if name == "lookup":
        owner.model.lookup = torch.ones(5)
    else:
        owner.model.get_submodule(name).weight = torch.nn.Parameter(torch.ones(7, 4))
    if not cached:
        client._cache_key = None
    with pytest.raises(CacheConfigMismatchError, match=name):
        client.load_weights(model, pair.config)
    assert model.first.item() == 7
    with pytest.raises(CacheConfigMismatchError, match=name):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("unused", ["unused.safetensors", "model.safetensors.index.json"])
def test_pt_ignores_unselected_files(pair, tables, tmp_path, draft, unused):
    (tmp_path / unused).touch()
    if draft:
        pair.runtime.speculative_config = NS(draft_model_config=pair.config)
    owner, client = pair.start(fmt="pt", draft=draft)
    assert owner.model_config.model == str(tmp_path)
    assert owner.vllm_config.model_config is pair.config
    if draft:
        assert owner.vllm_config.speculative_config.draft_model_config is pair.config
    assert pair.config.model == str(tmp_path)
    model = client.load_model(pair.runtime, pair.config)
    assert model.first.item() == 2
    client._cache_key = None
    client.load_weights(model, pair.config)
    assert client._cache_key == owner.cache_key
    torch.save({"w": torch.zeros(2)}, tmp_path / "model.pt")
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint"):
        client.load_weights(model, pair.config)


@pytest.mark.parametrize("tp", [0, 1])
@pytest.mark.parametrize("pp", [0, 1])
def test_padded_tp_table_on_one_pp_stage(pair, tmp_path, linear_ipc, monkeypatch, tp, pp):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab

    for module in (vocab, parameter, ipc_loader):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: tp)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: NS(world_size=2, rank_in_group=pp))
    pair.runtime.parallel_config.tensor_parallel_size = 2
    pair.runtime.parallel_config.pipeline_parallel_size = 2
    cfg = pair.config
    cfg.hf_text_config.num_hidden_layers = 4
    cfg.hf_text_config.vocab_size = 127
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    name = "lm_head" if pp else "embed_tokens"
    cls = vocab.ParallelLMHead if pp else vocab.VocabParallelEmbedding

    def create(config):
        model = torch.nn.Module()
        setattr(model, name, cls(config.hf_text_config.vocab_size, 4))
        return model

    def load(model, config):
        getattr(model, name).weight.data.fill_(3)

    linear_ipc(create, load)
    owner, client = pair.start(rank=pp * 2 + tp)
    model = client.load_model(pair.runtime, cfg)
    weight = getattr(model, name).weight
    assert weight.shape == (64, 4)
    client.load_weights(model, cfg)
    assert torch.all(weight == 3)
    cfg.hf_text_config.vocab_size = 128
    with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
        client.load_model(pair.runtime, cfg)
    cfg.hf_text_config.vocab_size = 127
    getattr(owner.model, name).weight = torch.nn.Parameter(torch.zeros(32, 4))
    with pytest.raises(CacheConfigMismatchError, match=name):
        client.load_model(pair.runtime, cfg)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
def test_quant_shape_contract(pair, tmp_path, linear_ipc, monkeypatch, mode):
    class Packed:
        supports_pre_processed_weights = True

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    shape = (8, 4)

    def create(config):
        model = torch.nn.Module()
        model.quant_method = Packed()
        model.weight = torch.nn.Parameter(torch.empty(shape))
        model.register_buffer("pre_scale", torch.empty(8))
        return model

    def load(model, config):
        model.weight = torch.nn.Parameter(torch.ones(shape).t())
        del model.pre_scale
        model.register_buffer("packed_scale", torch.ones(8, 1))

    linear_ipc(create, load)
    # Mirror a preprocessed method dropping its consumed placeholder.
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading",
                        lambda model, *a: delattr(model, "pre_scale"))
    owner, client = pair.start(mode=mode)
    model = client.load_model(pair.runtime, pair.config)
    assert model.weight.shape == (4, 8)
    assert model.packed_scale.shape == (8, 1)
    client.load_weights(model, pair.config)
    shape = (4, 8)
    with pytest.raises(CacheConfigMismatchError, match="quantization layout"):
        client.load_model(pair.runtime, pair.config)
    shape = (8, 4)
    owner.model.weight = torch.nn.Parameter(torch.ones(8, 4))
    with pytest.raises(CacheConfigMismatchError, match="weight"):
        client.load_model(pair.runtime, pair.config)
    with pytest.raises(CacheConfigMismatchError, match="weight"):
        client.load_weights(model, pair.config)


@pytest.mark.parametrize("fault", ["missing", "extra", "kind", "dtype", "split", "private"])
def test_shared_layout_preflight(pair, tables, monkeypatch, fault):
    owner, client = pair.start(fmt="pt")
    model = client.load_model(pair.runtime, pair.config)
    model.first.data.fill_(9)
    if fault == "missing":
        del owner.model.lookup
    elif fault == "extra":
        owner.model.register_buffer("extra", torch.zeros(2))
    elif fault == "kind":
        del owner.model.lookup
        owner.model.lookup = torch.nn.Parameter(torch.ones(4))
    elif fault == "dtype":
        owner.model.lookup = owner.model.lookup.double()
    elif fault == "split":
        model.lm_head.weight = model.embed_tokens.weight
    elif fault == "private":
        model._ipc_cache_excluded_buffers = ("scratch",)
        model.register_buffer("scratch", torch.ones(3))
        client.load_weights(model, pair.config)
        assert model.first.item() == 2
        assert torch.all(model.scratch == 1)
        return

    monkeypatch.setattr(daemon.TensorEntry, "rebuild", lambda *a: pytest.fail("premature rebuild"))
    with pytest.raises(CacheConfigMismatchError, match="lookup|extra|aliases"):
        client.load_weights(model, pair.config)
    assert model.first.item() == 9
    if fault != "split":
        with pytest.raises(CacheConfigMismatchError, match="lookup|extra"):
            client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("field", ["vision", "text", "effective"])
@pytest.mark.parametrize("cached", [False, True])
def test_table_reload_config_drift(pair, tables, field, cached):
    owner, client = pair.start(fmt="pt")
    model = client.load_model(pair.runtime, pair.config)
    model.first.data.fill_(9)
    if not cached:
        client._cache_key = None
    if field == "vision":
        pair.config.hf_config.vision_config.num_position_embeddings = 36
    elif field == "text":
        pair.config.hf_text_config.vocab_size = 127
    else:
        pair.config.get_vocab_size = lambda: 127
    with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
        client.load_weights(model, pair.config)
    assert model.first.item() == 9


def test_device_rebuild_metadata_before_open():
    from hcu_vllm_das.strict_preload.protocol import TensorEntry

    args = (torch.Tensor, (8, 4), (4, 1), 0, None, torch.float16, 0)
    entry = TensorEntry("param", ipc_args=args, tensor_shape=(8, 4))
    assert entry.layout() == ("param", (8, 4), torch.float16)
    entry.tensor_shape = (4, 8)
    with pytest.raises(CacheConfigMismatchError, match="shape"):
        entry.layout()
    entry.cpu_tensor = torch.zeros(4, 8)
    with pytest.raises(CacheConfigMismatchError, match="storage"):
        entry.layout()


def test_reload_interleaved_views():
    storage = torch.empty(12)
    # The spans intersect but the selected storage offsets are disjoint.
    assert ipc_loader._writable_layout(storage.as_strided((3, 2), (2, 3)))
    assert not ipc_loader._writable_layout(storage.as_strided((3, 2), (2, 4)))


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("fault", [
    "expand", "meta", "overlap", "rebuild", "source_meta", "shared_view", "replace", "ok",
])
def test_reload_stages_all_sources(pair, tmp_path, monkeypatch, mode, cached, fault):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    pair.layer.first = torch.nn.Parameter(torch.ones(1))
    pair.layer.register_buffer("last", torch.full((2, 2), 2.), persistent=False)
    owner, client = pair.start(mode=mode)
    if cached:
        client._cache_key = owner.cache_key
    target = torch.nn.Module()
    target.first = torch.nn.Parameter(torch.full((1,), 7.))
    last = torch.full((2, 2), 8.).t()
    if fault == "meta":
        last = last.to("meta")
    elif fault == "expand":
        last = last[:1].expand(2, 2)
    elif fault == "overlap":
        last = last.as_strided((2, 2), (1, 1))
    elif fault == "shared_view":
        last = torch.full((5,), 8.)[:4].view(2, 2)
    target.register_buffer("last", last, persistent=False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    for module in (ipc_loader, ipc_loader.native):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: pair.runtime)
    rebuild = daemon.TensorEntry.rebuild

    def open_tensor(entry, device):
        if entry.kind == "buffer":
            if fault == "rebuild":
                raise RuntimeError("cannot open last")
            if fault == "source_meta":
                return torch.empty_like(last, device="meta")
            if fault == "shared_view":
                return last.as_strided((2, 2), (2, 1), 1)
            if fault == "replace":
                torch.save({"w": torch.ones(2)}, tmp_path / "new")
                (tmp_path / "new").replace(tmp_path / "model.bin")
        return rebuild(entry, device)

    monkeypatch.setattr(daemon.TensorEntry, "rebuild", open_tensor)
    if fault == "ok":
        client.load_weights(target, pair.config)
        assert target.first.item() == 1 and torch.all(last == 2)
        return
    with pytest.raises(RuntimeError if fault == "rebuild" else CacheConfigMismatchError,
                       match="Checkpoint" if fault == "replace" else "last"):
        client.load_weights(target, pair.config)
    assert target.first.item() == 7
    assert last.is_meta or torch.all(last == 8)
    assert client._reload_entries is None


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fault", ["constructor", "layout", "reload", "uuid"])
def test_rejected_device_entries_released_once(pair, tables, monkeypatch, mode, fault):
    owner, client = pair.start(fmt="pt", mode=mode, fallback=True)
    # Use PyTorch's reduction tuple with inert IDs and no actual device import.
    events = []

    def release(cls, handle, offset, *, device):
        events.append(("counter", offset))

    monkeypatch.setattr(torch.TypedStorage, "_release_ipc_counter", classmethod(release))
    monkeypatch.setattr(client, "_send_release", lambda: events.append(("daemon", None)))
    export = daemon.export_entries

    def fake_device(model):
        entries, aliases = export(model)
        for i, entry in enumerate(entries.values()):
            tensor, entry.cpu_tensor = entry.cpu_tensor, None
            entry.ipc_args = (torch.Tensor, tensor.shape, tensor.stride(), 0,
                              torch.TypedStorage, tensor.dtype, 0, b"storage", tensor.nbytes,
                              0, False, b"counter", i, None, False)
        return entries, aliases

    def fail(*args, **kwargs):
        raise CacheConfigMismatchError("before import")

    monkeypatch.setattr(daemon, "export_entries", fake_device)
    if fault == "constructor":
        monkeypatch.setattr(ipc_loader.native, "initialize_model", fail)
    elif fault == "uuid":
        monkeypatch.setattr(client, "_check_gpu_uuid", fail)
    else:
        owner.model.lookup = torch.ones(5)
    if fault == "reload":
        with pytest.raises(CacheConfigMismatchError, match="lookup"):
            client.load_weights(tables(pair.config), pair.config)
    else:
        assert client.load_model(pair.runtime, pair.config).first.item() == 2
    expected = [("counter", i) for i in range(5)]
    if mode == "copy" and fault in ("constructor", "layout"):
        expected.append(("daemon", None))
    assert events == expected


def _device_entry(offset):
    from hcu_vllm_das.strict_preload.protocol import TensorEntry

    args = (torch.Tensor, (1,), (1,), 0, torch.TypedStorage, torch.float32,
            3, b"test-storage", 4, 0, False, b"test-counter", offset, None, False)
    return TensorEntry("param", ipc_args=args, tensor_shape=(1,))


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("fault", ["view", "ok", "open"])
def test_pytorch_device_transfer_ownership(monkeypatch, fault, cached):
    # Run PyTorch's rebuild_cuda_tensor and real tensor-view creation on
    # CPU storage. Stub only the device/storage calls and cache contents.
    from torch.multiprocessing import reductions
    from hcu_vllm_das.strict_preload.protocol import close_entries

    events = []
    value = torch.tensor([17.])
    storage = value.untyped_storage()

    def release(cls, handle, offset, *, device):
        events.append(("release", offset, device))

    def acquire(cls, device, handle, size, offset, counter, index, *args):
        if fault == "open":
            raise RuntimeError("cannot open")
        events.append(("storage", index, device))
        return storage

    def fail_view(*args):
        raise RuntimeError("invalid view")

    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: None)
    monkeypatch.setattr(torch.TypedStorage, "_new_shared_cuda", classmethod(acquire))
    monkeypatch.setattr(torch.TypedStorage, "_release_ipc_counter", classmethod(release))
    monkeypatch.setattr(reductions, "shared_cache", {})
    monkeypatch.setattr(reductions, "storage_from_cache",
                        lambda cls, key: storage if cached else None)
    entries = {"first": _device_entry(0), "unopened": _device_entry(1)}
    if fault == "view":
        monkeypatch.setattr(torch._utils, "_rebuild_tensor", fail_view)
        with pytest.raises(RuntimeError, match="invalid view"):
            entries["first"].rebuild(2)
    elif fault == "open" and not cached:
        with pytest.raises(RuntimeError, match="cannot open"):
            entries["first"].rebuild(2)
    else:
        assert entries["first"].rebuild(2).item() == 17
    close_entries(entries)
    close_entries(entries)
    first = ("release", 0, 2) if cached else ("storage", 0, 2)
    if fault == "open" and not cached:
        first = ("release", 0, 3)
    assert events == [first, ("release", 1, 3)]


@pytest.mark.parametrize("failure", ["export", "send", "sent"])
def test_producer_owns_device_references_until_send(pair, tables, monkeypatch, failure):
    owner, _ = pair.start(fmt="pt")
    released = []
    exported = []

    def device_entry(cls, tensor, kind):
        if failure == "export" and len(exported) == 2:
            raise RuntimeError("failed export")
        exported.append(tensor)
        return _device_entry(len(exported) - 1)

    def send(conn, response):
        if failure == "send":
            raise RuntimeError("failed send")

    def release(cls, handle, offset, *, device):
        released.append(offset)

    monkeypatch.setattr(daemon.TensorEntry, "from_tensor", classmethod(device_entry))
    monkeypatch.setattr(torch.TypedStorage, "_release_ipc_counter", classmethod(release))
    monkeypatch.setattr(daemon, "send_msg", send)
    request = {"cache_key": owner.cache_key, "mode": "copy"}
    if failure == "sent":
        owner._handle_get_state(None, request)
        assert len(exported) == 5 and not released
    else:
        with pytest.raises(RuntimeError, match="failed " + failure):
            owner._handle_get_state(None, request)
        assert released == list(range(2 if failure == "export" else 5))


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("inference", [True, False])
def test_reload_aiter_fp8_binding(pair, tmp_path, linear_ipc, monkeypatch, mode, cached, inference):
    from hcu_vllm_das.moe import aiter_fp8 as api

    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    problem = api.Problem(1, 2, 8, 4, 4, 1, torch.bfloat16)
    vendor = NS(need_shuffle=False, need_shuffle_scale=False, config={},
                solution_type="triton", quant_type="fp8_w8a8")
    config = api.ResolvedConfig(problem, vendor, "test", api._layout_key(problem, vendor),
                                api._definition_key(vendor))

    def create(cfg):
        model = torch.nn.Module()
        shapes = ((2, 8, 4), (2, 4, 4), (2, 8, 1), (2, 4, 1))
        for i, (name, shape) in enumerate(zip(names, shapes)):
            dtype = torch.float8_e4m3fn if i < 2 else torch.float32
            tensor = torch.zeros(shape, dtype=dtype)
            setattr(model, name, torch.nn.Parameter(tensor, requires_grad=False))
        return model

    def load(model, cfg):
        for i, tensor in enumerate(model.parameters()):
            tensor.copy_(torch.full(tensor.shape, float(i + 1)))

    linear_ipc(create, load)
    owner, client = pair.start(mode=mode)
    if cached:
        client._cache_key = owner.cache_key

    def request(key, *, is_reload):
        # Legacy torch pickle cannot round-trip CPU float8 storage. Deliver
        # the same exported entries in process, keeping the actual FP8 dtype.
        assert is_reload and key == owner.cache_key
        entries, aliases = daemon.export_entries(owner.model)
        client._reload_entries = entries
        return ipc_loader.WeightCacheState(
            entries, aliases, {}, loaded_rope_hash=owner.loaded_rope_parameters_hash,
        )

    monkeypatch.setattr(client, "_request_state", request)
    with torch.inference_mode(inference):
        target = create(pair.config)
        prepared = api.prepare_weights(*target.parameters(), config)
    params = tuple(target.parameters())
    assert all(v is None for v in prepared.versions) == inference
    for _ in range(2):
        client.load_weights(target, pair.config)
        prepared.validate_bindings(tuple(target.parameters()))
        assert prepared.is_current(tuple(target.parameters()))
        for i, tensor in enumerate(params):
            assert torch.all(tensor.float() == i + 1)
    if not inference:
        target.w13_weight_scale.add_(1)
        with pytest.raises(ValueError, match="Prepared AITER weights changed"):
            prepared.validate_bindings(params)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("layout", ["partial", "full", "adjacent", "interleaved", "tied"])
def test_reload_distinct_views(pair, tmp_path, linear_ipc, mode, cached, layout):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")

    def create(cfg):
        model = torch.nn.Module()
        model.first = torch.nn.Parameter(torch.tensor([1., 2.]))
        model.last = (model.first if layout == "tied"
                      else torch.nn.Parameter(torch.tensor([3., 4.])))
        return model

    linear_ipc(create, lambda *a: None)
    owner, client = pair.start(mode=mode)
    if cached:
        client._cache_key = owner.cache_key
    base = torch.full((4,), 7.)
    target = torch.nn.Module()
    left, right = {
        "partial": (base[:2], base[1:3]),
        "full": (base[:2], base[:2]),
        "adjacent": (base[:2], base[2:]),
        "interleaved": (base[::2], base[1::2]),
        "tied": (base[:2], None),
    }[layout]
    target.first = torch.nn.Parameter(left)
    target.last = target.first if right is None else torch.nn.Parameter(right)
    if layout in ("partial", "full"):
        with pytest.raises(CacheConfigMismatchError, match="overlap"):
            client.load_weights(target, pair.config)
        assert torch.all(base == 7)
        assert client._reload_entries is None
        return
    client.load_weights(target, pair.config)
    torch.testing.assert_close(target.state_dict(), owner.model.state_dict())
    assert (target.first is target.last) == (layout == "tied")


@pytest.mark.parametrize("layout", ["mixed", "wrapped", "large", "gaps", "empty"])
def test_reload_byte_regions(layout):
    from collections import defaultdict

    base = torch.empty(64, dtype=torch.uint8)
    if layout == "mixed":
        a, b = base.view(torch.int32)[::2], base[3::8]
    elif layout == "wrapped":
        data = bytearray(32)
        a = torch.frombuffer(data, dtype=torch.int32, count=2)
        b = torch.frombuffer(data, dtype=torch.uint8, offset=7)
        assert a.untyped_storage() is not b.untyped_storage()
    elif layout == "large":
        matrix = torch.empty(8192, 8)
        a, b = matrix[:, :3], matrix[:, 3:]
    elif layout == "gaps":
        # Common stride divisor 1, overlapping spans, no common bytes.
        a, b = base[:9:4], base[1:12:5]
    else:
        a, b = base[:0], base
    regions = defaultdict(list)
    ipc_loader._record_region(regions, "weight", a, write=True)
    ipc_loader._record_region(regions, "scale", b, write=True)
    if layout in ("mixed", "wrapped"):
        with pytest.raises(CacheConfigMismatchError, match="overlap"):
            ipc_loader._check_reload_regions(regions)
    else:
        ipc_loader._check_reload_regions(regions)


@pytest.mark.parametrize("same", [False, True])
def test_reload_protects_staged_readers(pair, tmp_path, linear_ipc, monkeypatch, same):
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")

    def create(cfg):
        model = torch.nn.Module()
        model.first = torch.nn.Parameter(torch.ones(2))
        model.register_buffer("last", torch.full((2,), 3.), persistent=False)
        return model

    linear_ipc(create, lambda *a: None)
    _, client = pair.start(mode="zero_copy")
    target = create(pair.config)
    target.first.data.fill_(7)
    target.last.fill_(8)
    rebuild = daemon.TensorEntry.rebuild

    def reopen(entry, device):
        if entry.kind == "buffer":
            # A later source may borrow an earlier destination. Writing
            # the first tensor would silently change the second source.
            return target.last.detach() if same else target.first.detach()
        return rebuild(entry, device)

    monkeypatch.setattr(daemon.TensorEntry, "rebuild", reopen)
    if same:
        client.load_weights(target, pair.config)
        assert torch.all(target.first == 1)
    else:
        with pytest.raises(CacheConfigMismatchError, match="overlap"):
            client.load_weights(target, pair.config)
        assert torch.all(target.first == 7)
    assert torch.all(target.last == 8)


@pytest.fixture
def minimax_ipc(pair, tmp_path, linear_ipc, monkeypatch):
    import sys

    from hcu_vllm_das.quantization.minimax31 import MiniMax31W4A8MoEMethod

    # Exercise both real postprocessors. Only the HIPC device packer is unavailable on CPU.
    monkeypatch.setitem(sys.modules, "deepgemm", NS(pack_w4a8_moe_hipc_weight=lambda x: x))
    monkeypatch.setattr(MiniMax31W4A8MoEMethod, "get_fused_moe_quant_config", lambda *a: None)
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: pair.runtime)
    torch.save({}, tmp_path / "model.bin")
    pair.config.quantization = "slimquant_w4a8"

    def create(config):
        layer = torch.nn.Module()
        for name, rows in (("w13", 8), ("w2", 4)):
            weight = torch.empty(1, rows, 2, dtype=torch.int8)
            scale = torch.empty(1, rows, 1, dtype=torch.float32)
            setattr(layer, name + "_weight", torch.nn.Parameter(weight, requires_grad=False))
            setattr(layer, name + "_weight_scale", torch.nn.Parameter(scale, requires_grad=False))
        backend = config.hf_config.quantization_config["hcu_minimax_routed_backend"]
        layer.quant_method = MiniMax31W4A8MoEMethod(
            NS(routed_backend=backend), NS(activation="swigluoai_uninterleave",
                                           hidden_dim=4, intermediate_size_per_partition=4),
        )
        return layer

    def load(layer, config):
        for tensor in layer.parameters():
            tensor.copy_(torch.arange(1, tensor.numel() + 1).reshape_as(tensor))

    def process(layer, *args, **kwargs):
        layer.quant_method.process_weights_after_loading(layer)

    send_release = ipc_loader.IpcModelLoader._send_release
    watch_daemon = ipc_loader.IpcModelLoader._watch_daemon
    linear_ipc(create, load)
    for module in (daemon.native, ipc_loader.native):
        monkeypatch.setattr(module, "process_weights_after_loading", process)

    def start(backend, *, lifecycle=False, **kwargs):
        if lifecycle:
            monkeypatch.setattr(ipc_loader.IpcModelLoader, "_send_release", send_release)
            monkeypatch.setattr(ipc_loader.IpcModelLoader, "_watch_daemon", watch_daemon)
        pair.config.hf_config.quantization_config = {"hcu_minimax_routed_backend": backend}
        return pair.start(**kwargs)

    return start


@pytest.mark.parametrize("old", ["deepgemm_hipc_v1", "bolt"])
@pytest.mark.parametrize("new", ["deepgemm_hipc_v1", "bolt"])
@pytest.mark.parametrize("loader", ["fresh", "cached", "original"])
def test_reload_minimax_packing(pair, minimax_ipc, old, new, loader):
    _, original = minimax_ipc(old)
    target = original.load_model(pair.runtime, pair.config)
    owner, client = minimax_ipc(new)
    if loader == "cached":
        client.load_model(pair.runtime, pair.config)
    elif loader == "original":
        client = original
    assert target.w13_weight_scale.shape == owner.model.w13_weight_scale.shape
    assert target.w13_weight_scale.dtype == owner.model.w13_weight_scale.dtype
    assert torch.equal(target.w13_weight_scale, owner.model.w13_weight_scale) == (old == new)
    for tensor in target.parameters():
        tensor.fill_(7)
    if old != new:
        key = client._cache_key
        with pytest.raises(CacheConfigMismatchError, match="quant"):
            client.load_weights(target, pair.config)
        assert client._cache_key is key
        assert all(torch.all(tensor == 7) for tensor in target.parameters())
    else:
        client.load_weights(target, pair.config)
        for actual, expected in zip(target.parameters(), owner.model.parameters()):
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("field", [
    "quantization", "runtime", "text", "compression", "moe_backend",
    "linear_backend", "linear_backend_per_quant",
])
def test_reload_quant_identity(pair, tmp_path, linear_ipc, monkeypatch, cached, field):
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: pair.runtime)
    torch.save({}, tmp_path / "model.bin")
    linear_ipc(lambda cfg: torch.nn.Linear(2, 2), lambda layer, cfg: layer.weight.data.fill_(1))
    hf = pair.config.hf_config
    hf.text_config = NS()
    _, client = pair.start()
    target = client.load_model(pair.runtime, pair.config)
    target.weight.data.fill_(7)
    if field == "quantization":
        pair.config.quantization = "fp8"
    elif field == "runtime":
        pair.config.quantization_config = {"runtime": True}
    elif field == "text":
        hf.text_config.quantization_config = {"ignore": ["qkv_proj"]}
    elif field == "compression":
        hf.compression_config = {"ignore": ["qkv_proj"]}
    else:
        setattr(pair.runtime.kernel_config, field,
                {"fp8": "aiter"} if field == "linear_backend_per_quant" else "aiter")
    if not cached:
        _, client = pair.start()
    with pytest.raises(CacheConfigMismatchError, match="quant"):
        client.load_weights(target, pair.config)
    assert torch.all(target.weight == 7)


@pytest.mark.parametrize("cached", [False, True])
def test_reload_quant_drift_during_import(pair, minimax_ipc, monkeypatch, cached):
    _, client = minimax_ipc("bolt")
    target = client.load_model(pair.runtime, pair.config)
    if not cached:
        _, client = minimax_ipc("bolt")
    for tensor in target.parameters():
        tensor.fill_(7)
    request = client._request_state

    def change_config(*args, **kwargs):
        state = request(*args, **kwargs)
        entry = list(state.entries.values())[-1]
        rebuild = entry.rebuild

        def rebuild_last(*args):
            pair.config.hf_config.quantization_config["hcu_minimax_routed_backend"] = "deepgemm_hipc_v1"
            return rebuild(*args)

        monkeypatch.setattr(entry, "rebuild", rebuild_last)
        return state

    monkeypatch.setattr(client, "_request_state", change_config)
    with pytest.raises(CacheConfigMismatchError, match="quant"):
        client.load_weights(target, pair.config)
    assert all(torch.all(tensor == 7) for tensor in target.parameters())


@pytest.mark.parametrize("new", ["bolt", "deepgemm_hipc_v1"])
def test_reload_disk_fallback_packing(pair, minimax_ipc, monkeypatch, new):
    minimax_ipc("deepgemm_hipc_v1")
    _, client = pair.start(fallback=True)
    monkeypatch.setattr(client, "_connect", _offline)
    disk = DefaultModelLoader.load_model

    def processed(*args, **kwargs):
        model = disk(*args, **kwargs)
        model.quant_method.process_weights_after_loading(model)
        return model

    monkeypatch.setattr(DefaultModelLoader, "load_model", processed)
    target = client.load_model(pair.runtime, pair.config)
    assert client._cache_key is None
    target.w13_weight_scale.fill_(7)
    owner, fresh = minimax_ipc(new)
    if new == "bolt":
        with pytest.raises(CacheConfigMismatchError, match="quantization layout"):
            fresh.load_weights(target, pair.config)
        assert torch.all(target.w13_weight_scale == 7)
    else:
        fresh.load_weights(target, pair.config)
        assert torch.equal(target.w13_weight_scale, owner.model.w13_weight_scale)


def test_reload_missing_packing_snapshot(pair, minimax_ipc):
    _, client = minimax_ipc("bolt")
    target = client.load_model(pair.runtime, pair.config)
    del target._hcu_ipc_quant_layout
    target.w13_weight_scale.fill_(7)
    with pytest.raises(CacheConfigMismatchError, match="Missing target quantization"):
        client.load_weights(target, pair.config)
    assert torch.all(target.w13_weight_scale == 7)


def test_reload_interleaved_columns(monkeypatch):
    from collections import defaultdict

    regions = defaultdict(list)
    matrix = torch.empty(16, 2048)
    for i, column in enumerate(matrix.unbind(1)):
        ipc_loader._record_region(regions, str(i), column, write=True)
    probe = ipc_loader._overlapping_regions
    monkeypatch.setattr(ipc_loader, "_overlapping_regions",
                        lambda *a: pytest.fail("unexpected pairwise scan"))
    ipc_loader._check_reload_regions(regions)
    monkeypatch.setattr(ipc_loader, "_overlapping_regions", probe)
    # The first block is in the next period, overlapping a later row.
    ipc_loader._record_region(regions, "source", matrix[1:, 0], write=False)
    with pytest.raises(CacheConfigMismatchError, match="storage overlap"):
        ipc_loader._check_reload_regions(regions)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("change", [
    "none", "fresh", "cached", "during_import", "runtime", "checkpoint", "compression", "backend",
])
def test_external_reload_quant_layout(pair, tmp_path, linear_ipc, monkeypatch, mode, change):
    torch.save({}, tmp_path / "model.bin")
    linear_ipc(lambda cfg: torch.nn.Linear(2, 2), lambda layer, cfg: layer.weight.data.fill_(1))
    # Standalone reloads have no active runtime. Only the backend case needs one.
    runtime = pair.runtime if change == "backend" else None
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: runtime)
    _, client = pair.start(mode=mode)
    target = torch.nn.Linear(2, 2)
    client.load_weights(target, pair.config)
    assert torch.all(target.weight == 1)
    assert not hasattr(target, "_hcu_ipc_quant_layout")
    for param in target.parameters():
        param.data.fill_(7)

    if change == "none":
        client.load_weights(target, pair.config)
        assert torch.all(target.weight == 1)
        return
    if change in ("fresh", "cached"):
        pair.config.quantization = "fp8"
        if change == "fresh":
            _, client = pair.start(mode=mode)
    elif change == "runtime":
        pair.config.quantization_config = {"runtime": True}
    elif change == "checkpoint":
        pair.config.hf_config.quantization_config = {"ignore": ["qkv_proj"]}
    elif change == "compression":
        pair.config.hf_config.compression_config = {"ignore": ["qkv_proj"]}
    elif change == "backend":
        pair.runtime.kernel_config.linear_backend_per_quant = {"fp8": "aiter"}
    else:
        rebuild = daemon.TensorEntry.rebuild
        opened = []

        def switch_after_last(entry, index):
            tensor = rebuild(entry, index)
            opened.append(entry)
            if len(opened) == 2:
                pair.config.quantization = "fp8"
            return tensor

        monkeypatch.setattr(daemon.TensorEntry, "rebuild", switch_after_last)

    key = client._cache_key
    with pytest.raises(CacheConfigMismatchError, match="quantization"):
        client.load_weights(target, pair.config)
    if change == "during_import":
        assert len(opened) == 2
    assert all(torch.all(param == 7) for param in target.parameters())
    assert client._cache_key is key
    assert client._reload_entries is None


def _offline(timeout):
    raise ConnectionRefusedError()


@pytest.mark.parametrize("first", ["ipc", "disk"])
@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("size", [127, 128])
def test_reload_padded_vocab(pair, tmp_path, linear_ipc, monkeypatch, first, mode, size):
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab

    monkeypatch.setattr(vocab, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vocab, "get_tensor_model_parallel_world_size", lambda: 1)
    path = tmp_path / "model.bin"
    cfg = pair.config
    cfg.hf_text_config.vocab_size = 128
    torch.save(torch.full((128, 4), 128.), path)

    def create(config):
        model = torch.nn.Module()
        model.embed_tokens = vocab.VocabParallelEmbedding(config.hf_text_config.vocab_size, 4)
        return model

    def load(model, config):
        table = model.embed_tokens
        table.weight_loader(table.weight, torch.load(path, weights_only=True))

    linear_ipc(create, load)
    _, loader = pair.start(fallback=True)
    if first == "disk":
        monkeypatch.setattr(loader, "_connect", _offline)
    target = loader.load_model(pair.runtime, cfg)
    assert (loader._cache_key is None) == (first == "disk")
    weight = target.embed_tokens.weight
    assert torch.all(weight[127] == 128)
    cfg.hf_text_config.vocab_size = size
    torch.save(torch.full((size, 4), 3.), path)
    owner, fresh = pair.start(mode=mode)
    assert owner.model.embed_tokens.weight.shape == weight.shape == (128, 4)
    if size == 127:
        assert torch.all(owner.model.embed_tokens.weight[127] == 0)
        with pytest.raises(CacheConfigMismatchError, match="attention_layout"):
            fresh.load_weights(target, cfg)
        assert torch.all(weight == 128)
        assert fresh._cache_key is None
    else:
        fresh.load_weights(target, cfg)
        assert torch.all(weight == 3)


@pytest.mark.parametrize("old", ["deepgemm_hipc_v1", "bolt"])
@pytest.mark.parametrize("stage", ["same", "retry", "postprocess", "response", "constructor"])
def test_minimax_layout_transition(pair, minimax_ipc, monkeypatch, old, stage):
    other = "bolt" if old != "bolt" else "deepgemm_hipc_v1"
    owner, client = minimax_ipc(old)
    cfg = pair.config
    if stage in ("same", "retry", "postprocess"):
        pair.runtime.load_config = LoadConfig(load_format="auto")
        retry = daemon.WeightCacheDaemon(pair.runtime, 0, 0, "unused")
        key = retry.cache_key

        def fail(*args):
            raise RuntimeError("read failed")

        with monkeypatch.context() as patch:
            patch.setattr(pair.loader, "load_weights", fail)
            with pytest.raises(RuntimeError, match="read failed"):
                retry.get_model()
        if stage == "same":
            result = retry.get_model()
            assert torch.equal(result.w13_weight_scale, owner.model.w13_weight_scale)
            return
        if stage == "retry":
            cfg.hf_config.quantization_config["hcu_minimax_routed_backend"] = other
        else:
            process = daemon.native.process_weights_after_loading

            def change(*args):
                process(*args)
                cfg.hf_config.quantization_config["hcu_minimax_routed_backend"] = other

            monkeypatch.setattr(daemon.native, "process_weights_after_loading", change)
        with pytest.raises(RuntimeError, match="quantization"):
            retry.get_model()
        assert retry.cache_key.quant_config_hash == key.quant_config_hash
        return

    if stage == "response":
        request = client._request_state

        def change(*args, **kw):
            state = request(*args, **kw)
            cfg.hf_config.quantization_config["hcu_minimax_routed_backend"] = other
            return state

        monkeypatch.setattr(client, "_request_state", change)
    else:
        create = ipc_loader.native.initialize_model

        def change(**kw):
            cfg.hf_config.quantization_config["hcu_minimax_routed_backend"] = other
            return create(**kw)

        monkeypatch.setattr(ipc_loader.native, "initialize_model", change)
    with pytest.raises(CacheConfigMismatchError, match="quantization"):
        client.load_model(pair.runtime, cfg)
    assert client._cache_key is None


@pytest.mark.parametrize("stage", ["pack", "export", "mapping", "reload"])
def test_minimax_resolved_packing(pair, minimax_ipc, monkeypatch, stage):
    # Keep the HF config fixed. A parsed quantizer or packed layer can still
    # disagree with it, even if both sides pass the config hash check.
    owner, client = minimax_ipc("deepgemm_hipc_v1")
    if stage == "pack":
        process = daemon.native.process_weights_after_loading

        def wrong_order(model, *args):
            model.quant_method.quant_config.routed_backend = "bolt"
            process(model, *args)

        monkeypatch.setattr(daemon.native, "process_weights_after_loading", wrong_order)
        with pytest.raises(RuntimeError, match="quantization"):
            minimax_ipc("deepgemm_hipc_v1")
        return
    if stage == "mapping":
        create = ipc_loader.native.initialize_model

        def stale_method(**kw):
            model = create(**kw)
            model.quant_method.quant_config.routed_backend = "bolt"
            return model

        monkeypatch.setattr(ipc_loader.native, "initialize_model", stale_method)
    if stage == "reload":
        model = client.load_model(pair.runtime, pair.config)
        model.w13_weight_scale.fill_(7)
        model._minimax31_expert_layout = "signed-high-nibble-first-interleaved-v1"
        with pytest.raises(CacheConfigMismatchError, match="quantization"):
            client.load_weights(model, pair.config)
        assert torch.all(model.w13_weight_scale == 7)
        return
    if stage == "export":
        owner.model._minimax31_expert_layout = "signed-high-nibble-first-interleaved-v1"
    with pytest.raises(CacheConfigMismatchError, match="quantization"):
        client.load_model(pair.runtime, pair.config)


@pytest.mark.parametrize("field", ["rope", "bias", "tie", "pp", "vision", "missing"])
def test_disk_reload_original_layout(pair, tables, monkeypatch, field):
    from vllm import envs

    cfg = pair.config
    if field == "pp":
        pair.runtime.parallel_config.pipeline_parallel_size = 2
        cfg.hf_text_config.num_hidden_layers = 32
        monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: NS(world_size=2, rank_in_group=0))
        monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "15,17")
    _, client = pair.start(fmt="pt", fallback=True)
    monkeypatch.setattr(client, "_connect", _offline)
    model = client.load_model(pair.runtime, cfg)
    assert client._cache_key is None
    model.first.data.fill_(7)
    if field == "rope":
        cfg.hf_text_config.rope_parameters = {"rope_theta": 1000}
    elif field == "bias":
        cfg.hf_text_config.mlp_bias = True
    elif field == "tie":
        cfg.hf_text_config.tie_word_embeddings = True
    elif field == "pp":
        monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "16,16")
    elif field == "vision":
        cfg.hf_config.vision_config.patch_size = 14
    else:
        del model._hcu_ipc_layout
    _, fresh = pair.start(fmt="pt")
    with pytest.raises(CacheConfigMismatchError, match="RoPE|bias|tie_word|PP layer|attention_layout|Missing"):
        fresh.load_weights(model, cfg)
    assert model.first.item() == 7
    assert fresh._cache_key is None


@pytest.mark.parametrize("field", ["vocab", "quantization"])
def test_disk_layout_drift_during_load(pair, tables, monkeypatch, field):
    _, client = pair.start(fmt="pt", fallback=True)
    monkeypatch.setattr(client, "_connect", _offline)
    disk = DefaultModelLoader.load_model

    def changed(*args, **kw):
        model = disk(*args, **kw)
        if field == "vocab":
            pair.config.hf_text_config.vocab_size = 127
        else:
            pair.config.quantization = "fp8"
        return model

    monkeypatch.setattr(DefaultModelLoader, "load_model", changed)
    with pytest.raises(CacheConfigMismatchError, match="attention_layout|quantization"):
        client.load_model(pair.runtime, pair.config)
    assert client._cache_key is None


@pytest.mark.parametrize("origin", ["copy", "fallback", "zero_copy"])
@pytest.mark.parametrize("change", ["same", "vocab", "quant", "rope", "missing", "eos", "seed"])
def test_private_draft_update(pair, tables, monkeypatch, origin, change):
    from hcu_adapter import model_load
    from hcu_adapter.bridges import vllm_model_load as bridge
    from hcu_vllm_das.strict_preload import activation

    monkeypatch.setattr(model_load._mutation_guards, "callbacks", {})
    bridge.register_model_mutation_guard(activation.ENTRY, activation._guard_shared_weights)
    draft = pair.config
    if change in ("eos", "seed"):
        draft.hf_text_config.ple_layer_ids = [0]
        draft.hf_text_config.eos_token_id = 2
    # The target is intentionally incompatible even in the success case.
    pair.runtime.model_config = copy.deepcopy(draft)
    pair.runtime.model_config.hf_text_config.vocab_size = 64
    spec = pair.runtime.speculative_config = NS(
        draft_model_config=draft, apply_draft_overrides=lambda runtime: runtime)
    _, client = pair.start(fmt="pt", draft=True, fallback=origin == "fallback",
                           mode="zero_copy" if origin == "zero_copy" else "copy")
    if origin == "fallback":
        monkeypatch.setattr(client, "_connect", _offline)
    model = client.load_model(pair.runtime, draft)
    worker = NS(model_runner=NS(get_model=lambda: torch.nn.Module(),
                               get_draft_model=lambda: model),
                speculative_config=spec, vllm_config=pair.runtime)
    if change == "vocab":
        draft.hf_text_config.vocab_size = 127
    elif change == "quant":
        draft.quantization = "fp8"
    elif change == "rope":
        draft.hf_text_config.rope_parameters = {"rope_theta": 1234}
    elif change == "eos":
        draft.hf_text_config.eos_token_id = 0
    elif change == "seed":
        draft.hf_text_config.seed = 1235
    elif change == "missing":
        spec.draft_model_config = None

    def update():
        bridge.dispatch_model_mutation(worker, operation="start_weight_update", role="draft")
        model.embed_tokens.weight.data[127].zero_()

    if origin != "zero_copy" and change == "same":
        update()
        assert torch.all(model.embed_tokens.weight[127] == 0)
    else:
        reason = "zero_copy" if origin == "zero_copy" else "attention_layout|quantization|RoPE|draft|ple_config_hash"
        with pytest.raises(bridge.ModelMutationError, match=reason):
            update()
        assert torch.all(model.embed_tokens.weight[127] == 2)


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("stage", [
    "ok", "rebuild_method", "rebuild_config", "post_method", "post_config", "post_marker",
])
def test_mapping_commit(pair, minimax_ipc, monkeypatch, mode, fallback, stage):
    owner, client = minimax_ipc("deepgemm_hipc_v1", mode=mode, fallback=fallback, lifecycle=True)
    events = []
    cfg = pair.config
    init = ipc_loader.native.initialize_model
    rebuild = daemon.TensorEntry.rebuild
    process = ipc_loader.native.process_weights_after_loading
    disk = DefaultModelLoader.load_model
    release = owner._handle_release
    mapped = []

    def create(**kwargs):
        mapped.append(init(**kwargs))
        return mapped[-1]

    def change(model, phase):
        if stage == phase + "_method":
            model.quant_method.quant_config.routed_backend = "bolt"
        elif stage == phase + "_config":
            cfg.hf_config.quantization_config["hcu_minimax_routed_backend"] = "bolt"
        elif stage == phase + "_marker":
            model._minimax31_expert_layout = "wrong"

    opened = 0

    def last(entry, index):
        nonlocal opened
        result = rebuild(entry, index)
        opened += 1
        if opened == 4:
            change(mapped[0], "rebuild")
        return result

    def finish(model, *args):
        events.append("post")
        process(model, *args)
        change(model, "post")

    def retry(*args, **kwargs):
        events.append("disk")
        model = disk(*args, **kwargs)
        process(model)
        return model

    def released(conn):
        events.append("release")
        release(conn)

    def watch(conn, socket_path):
        events.append("watch")
        conn.close()
        watched.set()

    watched = threading.Event()
    monkeypatch.setattr(ipc_loader.native, "initialize_model", create)
    monkeypatch.setattr(daemon.TensorEntry, "rebuild", last)
    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", finish)
    monkeypatch.setattr(DefaultModelLoader, "load_model", retry)
    monkeypatch.setattr(owner, "_handle_release", released)
    monkeypatch.setattr(client, "_resolve_socket_path", lambda: "/unused")
    monkeypatch.setattr(client, "_wait_for_daemon_exit", watch)
    if not fallback and stage != "ok":
        with pytest.raises(CacheConfigMismatchError, match="quantization"):
            client.load_model(pair.runtime, cfg)
    else:
        result = client.load_model(pair.runtime, cfg)
        assert (result is mapped[0]) == (stage == "ok")
        if stage != "ok":
            assert not hasattr(result, "_hcu_ipc_generation")
            expected = [1, 5, 2, 6, 3, 7, 4, 8] if stage.endswith("_config") else list(range(1, 9))
            assert result.w13_weight_scale.flatten().tolist() == expected
    expected_events = [] if stage.startswith("rebuild") else ["post"]
    if mode == "copy" and (stage == "ok" or fallback):
        expected_events.append("release")
    if mode == "zero_copy" and stage == "ok":
        assert watched.wait(5)
        expected_events.append("watch")
    if fallback and stage != "ok":
        expected_events.append("disk")
    assert events == expected_events
    assert (client._cache_key is not None) == (stage == "ok")
    assert client._watch_socket is None and not client.daemon_lost.is_set()
    owner._prune_watchers()
    assert not owner._watchers


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("field", ["vocab", "rope"])
def test_postprocess_layout_drift(pair, tables, monkeypatch, mode, field):
    _, client = pair.start(fmt="pt", mode=mode)

    def drift(model, config, device):
        if field == "vocab":
            config.hf_text_config.vocab_size = 127
        else:
            config.hf_text_config.rope_parameters = {"rope_theta": 42}

    monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading", drift)
    with pytest.raises(CacheConfigMismatchError, match="attention_layout|RoPE"):
        client.load_model(pair.runtime, pair.config)
    assert client._cache_key is None
    assert client._watch_socket is None


@pytest.fixture
def ple_lookup(pair, linear_ipc, monkeypatch, tmp_path):
    # Use Core's real EOS attribute, multipliers and vocabulary layout.
    # Only the backing table needs a CPU substitute for the TP device layer.
    from vllm.models.qwen4_exp.amd import ple_layer

    torch.save({}, tmp_path / "model.bin")
    text = pair.config.hf_text_config
    vars(text).update(ple_layer_ids=[0], ngram_size=3, heads_per_ngram=1, vocab_size=128,
                      eos_token_id=2, seed=1234, ngram_vocab_size_base=31,
                      make_ngram_vocab_size_divisible_by=8)
    monkeypatch.setattr(ple_layer, "get_current_vllm_config", lambda: pair.runtime)
    monkeypatch.setattr(ple_layer, "Qwen4ExpPLEDeviceEmbedding",
                        lambda rows, dim, **kw: torch.nn.Embedding(rows, dim))
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: pair.runtime)

    def create(cfg):
        return ple_layer.Qwen4ExpNGramEmbedding(cfg.hf_text_config, 4, 0, 8, "ple", "ple")

    def load(model, cfg):
        model.ngram_embedding.weight.data.fill_(1)

    linear_ipc(create, load)
    return text


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("origin", ["fresh", "cached", "fallback"])
@pytest.mark.parametrize("change", ["same", "eos", "rebuild"])
def test_ple_lookup_reload(pair, ple_lookup, monkeypatch, mode, origin, change):
    initial_mode = mode if origin == "cached" else "copy"
    _, loader = pair.start(fallback=origin == "fallback", mode=initial_mode)
    if origin == "fallback":
        monkeypatch.setattr(loader, "_connect", _offline)
    model = loader.load_model(pair.runtime, pair.config)
    if origin == "cached" and mode == "zero_copy":
        # Exercise the unchanged generation without modifying the shared table.
        original = 1
    else:
        original = 7
        model.ngram_embedding.weight.data.fill_(original)
    if change == "eos":
        ple_lookup.eos_token_id = 0
    if origin != "cached":
        _, loader = pair.start(mode=mode)
    if change == "rebuild":
        rebuild = daemon.TensorEntry.rebuild

        def drift(entry, index):
            result = rebuild(entry, index)
            ple_lookup.seed = 1235
            return result

        monkeypatch.setattr(daemon.TensorEntry, "rebuild", drift)
    if change == "same":
        loader.load_weights(model, pair.config)
        assert torch.all(model.ngram_embedding.weight == 1)
    else:
        with pytest.raises(CacheConfigMismatchError, match="ple_config_hash"):
            loader.load_weights(model, pair.config)
        assert model.eos_token_id == 2
        assert torch.all(model.ngram_embedding.weight == original)


@pytest.mark.parametrize("stage", ["same", "retry", "postprocess"])
def test_ple_lookup_retry(pair, ple_lookup, monkeypatch, stage):
    pair.runtime.load_config = LoadConfig(load_format="auto")
    owner = daemon.WeightCacheDaemon(pair.runtime, 0, 0, "unused")
    key = owner.cache_key

    def fail(*args):
        raise RuntimeError("read failed")

    with monkeypatch.context() as patch:
        patch.setattr(pair.loader, "load_weights", fail)
        with pytest.raises(RuntimeError, match="read failed"):
            owner.get_model()
    if stage == "same":
        assert owner.get_model().eos_token_id == 2
        return
    if stage == "retry":
        ple_lookup.seed = 1235
        monkeypatch.setattr(pair.loader, "create_model", lambda *a: pytest.fail("stale retry"))
    else:
        monkeypatch.setattr(daemon.native, "process_weights_after_loading",
                            lambda *a: setattr(ple_lookup, "seed", 1235))
    with pytest.raises(RuntimeError, match="ple_config_hash"):
        owner.get_model()
    assert owner.cache_key.ple_config_hash == key.ple_config_hash


@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("stage", ["export", "response", "postprocess"])
def test_ple_lookup_mapping(pair, ple_lookup, monkeypatch, mode, stage):
    owner, client = pair.start(mode=mode)
    if stage == "export":
        owner.model_config.hf_text_config.seed = 1235
    elif stage == "response":
        request = client._request_state

        def drift(*args, **kw):
            state = request(*args, **kw)
            ple_lookup.seed = 1235
            return state

        monkeypatch.setattr(client, "_request_state", drift)
    else:
        monkeypatch.setattr(ipc_loader.native, "process_weights_after_loading",
                            lambda *a: setattr(ple_lookup, "seed", 1235))
    with pytest.raises(CacheConfigMismatchError, match="ple_config_hash"):
        client.load_model(pair.runtime, pair.config)
    assert client._cache_key is None
    assert client._watch_socket is None


def test_ple_lookup_external(pair, ple_lookup):
    model = pair.loader.create_model(pair.runtime, pair.config)
    model.ngram_embedding.weight.data.fill_(7)
    ple_lookup.eos_token_id = 0
    _, client = pair.start()
    with pytest.raises(CacheConfigMismatchError, match="Missing original PLE"):
        client.load_weights(model, pair.config)
    assert torch.all(model.ngram_embedding.weight == 7)


@pytest.mark.parametrize("stage", ["fresh", "cached", "export"])
def test_ple_lookup_engram(pair, ple_lookup, stage):
    owner, client = pair.start()
    model = client.load_model(pair.runtime, pair.config)
    model.ngram_embedding.weight.data.fill_(7)
    runtime = owner.vllm_config if stage == "export" else pair.runtime
    runtime.engram_config = NS(cpu_offload=False, compute_hash=lambda: "new-engram")
    if stage == "fresh":
        _, client = pair.start()
    with pytest.raises(CacheConfigMismatchError, match="engram_config_hash"):
        client.load_weights(model, pair.config)
    assert torch.all(model.ngram_embedding.weight == 7)


def _ple_shards(tmp_path, kind, defect):
    from safetensors.torch import load_file

    dtype = torch.bfloat16 if kind == "bf16" else torch.int8
    tensors = {}
    for i, value in enumerate((7, 11)):
        prefix = f"ngram_embedding.shard_{i}."
        if i == 0 or defect != "missing_rows":
            tensors[prefix + "weight"] = torch.full((36, 4), value, dtype=dtype)
        if kind != "bf16" and (i == 0 or defect != "missing_scale"):
            tensors[prefix + "weight_scale"] = torch.full((36, 1), 0.5)
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    shards = list(load_file(path).items())
    if defect in ("overlap", "overlap_scale"):
        key = "ngram_embedding.shard_1." + ("weight" if defect == "overlap" else "weight_scale")
        shards.append((key, torch.full_like(tensors[key], 9)))
    return [] if defect == "empty" else shards


def _ple_multipliers(layer, seed):
    return torch.tensor(layer._make_layer_multipliers(
        ngram_size=3, unigram_vocab_size=128, seed=seed, ple_dense_layer_id=0,
    ))


def _ple_table(kind, rank, padding=0):
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEPerRowEmbeddingMethod
    from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding
    from hcu_vllm_das.quantization.qwen4_channel_fp8 import Qwen4Bf16PleMethod
    from hcu_vllm_das.qwen4.ple_loader import HcuQwen4NGramEmbedding

    # Exercise the checkpoint loader without a device or UVA registration.
    layer = HcuQwen4NGramEmbedding.__new__(HcuQwen4NGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.split_ngram_parts = 2
    sizes, offsets, _ = layer._make_vocab_layout(
        ngram_vocab_size_base=31, ngram_heads=2, ple_dense_layer_id=0,
    )
    layer.register_buffer("layer_multipliers", _ple_multipliers(layer, 1234))
    layer.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes))
    layer.register_buffer("ngram_heads_offsets", torch.tensor(offsets))
    table = layer.ngram_embedding = PLEVocabParallelEmbedding.__new__(PLEVocabParallelEmbedding)
    torch.nn.Module.__init__(table)
    table.org_vocab_size = 72
    table.tp_rank = rank or 0
    table.tp_size = 1 if rank is None else 2
    rows = 72 if rank is None else 36
    start = 36 * (rank or 0)
    table.shard_indices = NS(org_vocab_start_index=start, org_vocab_end_index=start + rows)
    table.quant_method = (Qwen4Bf16PleMethod() if kind == "bf16"
                          else Qwen4ExpPLEPerRowEmbeddingMethod(torch.int8))
    if kind == "explicit":
        from hcu_vllm_das.qwen4.ple import Qwen4ExpPLEPerRowEmbeddingMethod as PluginPerRow

        table.quant_method = PluginPerRow(torch.int8)
    rows += padding
    table.allocate_embedding_weight = lambda r, c, dtype: torch.full((r, c), -17, dtype=dtype)
    table.quant_method.create_weights(table, 4, [rows], 4, 72, torch.bfloat16,
                                      weight_loader=table.weight_loader)
    return layer


@pytest.mark.parametrize("origin,kind", [
    ("disk", "inferred"), ("fallback", "inferred"),
    ("disk", "bf16"), ("fallback", "bf16"), ("producer", "bf16"),
])
@pytest.mark.parametrize("rank", [None, 0, 1])
@pytest.mark.parametrize("defect", [None, "missing_rows", "overlap", "empty"])
def test_ple_checkpoint_coverage(pair, linear_ipc, tmp_path, monkeypatch, origin, rank, kind, defect):
    """Reject incomplete local tables before returning from disk or publishing via IPC."""
    shards = _ple_shards(tmp_path, kind, defect)

    def create(config):
        return _ple_table(kind, rank)

    def load(layer, config):
        layer.load_weights(shards)
        table = layer.ngram_embedding
        table.quant_method.process_weights_after_loading(table)

    if origin == "fallback":
        _, client = pair.start(fallback=True)
        monkeypatch.setattr(client, "_connect", _offline)
    disk = linear_ipc(create, load)

    def run():
        if origin == "producer":
            owner, _ = pair.start(mode="zero_copy")
            return owner.model
        return disk(pair.config) if origin == "disk" else client.load_model(pair.runtime, pair.config)

    # All nonempty defects are in shard 1, outside rank 0's range.
    if defect == "empty" or (rank != 0 and defect is not None):
        reason = "overlapping" if defect == "overlap" else "missing"
        with pytest.raises(ValueError, match=reason):
            run()
        return
    model = run()
    expected = torch.tensor([7, 11]).repeat_interleave(36)
    if rank is not None:
        expected = expected.chunk(2)[rank]
    assert torch.all(model.ngram_embedding.weight == expected[:, None])
    if kind == "inferred":
        assert torch.all(model.ngram_embedding.weight_scale == 0.5)


@pytest.mark.parametrize("defect,reason", [("missing_scale", "missing"), ("overlap_scale", "overlapping")])
def test_inferred_ple_scale_coverage(linear_ipc, tmp_path, defect, reason):
    with pytest.raises(ValueError, match=reason):
        _ple_table("inferred", None).load_weights(_ple_shards(tmp_path, "inferred", defect))


@pytest.mark.parametrize("kind", ["bf16", "inferred"])
def test_ple_incremental_coverage(linear_ipc, tmp_path, kind):
    from hcu_vllm_das.qwen4.ple_loader import ple_weight_update

    model = _ple_table(kind, 1)
    shards = _ple_shards(tmp_path, kind, None)
    model.load_weights(shards)
    model.load_weights([])  # Unrelated reload.
    ple_weight_update(model, "start")
    try:
        model.load_weights([])
        ple_weight_update(model, "validate")
        # An update supplying only another rank's shard still touches this table.
        model.load_weights([shards[0]])
        with pytest.raises(ValueError, match="missing"):
            ple_weight_update(model, "validate")
    finally:
        ple_weight_update(model, "abort")

    # A fresh transaction may span several loader calls in any order.
    ple_weight_update(model, "start")
    try:
        for shard in reversed(shards):
            model.load_weights([shard])
        ple_weight_update(model, "validate")
    finally:
        ple_weight_update(model, "finish")


def _ple_worker(model, monkeypatch):
    from functools import partial

    from vllm.distributed.weight_transfer.nccl_engine import NCCLWeightTransferEngine
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
    from hcu_adapter.bridges import vllm_worker
    from hcu_vllm_das.qwen4.ple_loader import ple_weight_update

    model._hcu_ple_weight_update = partial(ple_weight_update, model)
    record_metadata_for_reloading(model)
    monkeypatch.setattr(vllm_worker, "_check_optimized_owners", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    worker = object.__new__(vllm_worker.Worker)
    worker.vllm_config = NS(
        parallel_config=NS(), model_config=NS(dtype=torch.bfloat16),
        weight_transfer_config=NS(backend="nccl"), load_config=NS(load_format="auto"),
    )
    worker.model_runner = NS(reset_lora_state=lambda: None)
    worker._weight_update_active = False
    engine = worker.weight_transfer_engine = NCCLWeightTransferEngine(
        worker.vllm_config.weight_transfer_config, worker.vllm_config, torch.device("cpu"), model
    )

    def send(entries):
        values = iter(tensor for _, tensor in entries)
        engine.model_update_group = NS(broadcast=lambda out, **kw: out.copy_(next(values)))
        worker.update_weights(dict(
            names=[name for name, _ in entries],
            dtype_names=[str(t.dtype).removeprefix("torch.") for _, t in entries],
            shapes=[list(t.shape) for _, t in entries],
        ))

    return worker, send


@pytest.mark.parametrize("kind", ["bf16", "inferred"])
@pytest.mark.parametrize("rank", [None, 0, 1])
@pytest.mark.parametrize("split", [False, True])
def test_ple_worker_transfer(linear_ipc, monkeypatch, tmp_path, kind, rank, split):
    """Use Core's unpacked NCCL loop and layerwise reload, including the Worker boundary."""
    model = _ple_table(kind, rank)
    shards = _ple_shards(tmp_path, kind, None)
    model.load_weights(shards)
    table = model.ngram_embedding
    original = table.weight
    before = original.detach().clone()
    worker, send = _ple_worker(model, monkeypatch)
    expected = torch.tensor([9, 13]).repeat_interleave(36)
    if rank is not None:
        expected = expected.chunk(2)[rank]
    updated = [(name, value + (2 if name.endswith(".weight") else 0.25))
               for name, value in shards]
    updated.sort(key=lambda item: item[0].endswith(".weight"))  # Scales first.

    # Both ranks receive the same truncated broadcast. Even the owner of
    # shard 0 must not commit its new rows before the stream is checked.
    worker.start_weight_update()
    send([(name, value) for name, value in updated if "shard_0" in name])
    with pytest.raises(ValueError, match="missing"):
        worker.finish_weight_update()
    assert table.weight is original and torch.equal(original, before)
    if kind == "inferred":
        assert torch.all(table.weight_scale == 0.5)
    assert not worker._weight_update_active
    assert not hasattr(model, "_hcu_ple_update_state")

    # A late duplicate must abort even if every rank has already seen all rows.
    worker.start_weight_update()
    send(updated)
    assert torch.equal(original, before)
    with pytest.raises(ValueError, match="overlapping"):
        send(updated[-1:])
    assert table.weight is original and torch.equal(original, before)
    assert not worker._weight_update_active
    assert not hasattr(model, "_hcu_ple_update_state")

    # Retry the complete update on the same worker.
    worker.start_weight_update()
    if split:
        for entry in updated:
            send([entry])
    else:
        send(updated)
    assert torch.equal(original, before)
    worker.finish_weight_update()
    assert table.weight is original and torch.all(original == expected[:, None])
    if kind == "inferred":
        assert torch.all(table.weight_scale == 0.75)
    assert not hasattr(model, "_hcu_ple_update_state")


def _ple_tables(kind, rank, tmp_path):
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from hcu_vllm_das.qwen4.ple_loader import ple_checkpoint_loading

    class Tables(torch.nn.Module):
        def load_weights(self, weights):
            with ple_checkpoint_loading(self):
                return AutoWeightsLoader(self).load_weights(weights)

    model = Tables()
    shards = _ple_shards(tmp_path, kind, None)
    for name in ("first", "second"):
        layer = _ple_table(kind, rank)
        model.add_module(name, layer)
        layer.load_weights(shards)
    return model, shards


@pytest.mark.parametrize("kind", ["bf16", "inferred", "explicit"])
@pytest.mark.parametrize("rank", [None, 0, 1])
@pytest.mark.parametrize("whole", [False, True])
def test_ple_worker_tables(linear_ipc, monkeypatch, tmp_path, kind, rank, whole):
    """A rejected broadcast must leave both tables intact through abort and retry."""
    model, shards = _ple_tables(kind, rank, tmp_path)
    originals = list(model.parameters())
    before = [p.detach().clone() for p in originals]
    worker, send = _ple_worker(model, monkeypatch)
    updated = [(name, value + (2 if name.endswith(".weight") else 0.25))
               for name, value in shards]
    entries = updated
    if whole:
        entries = [
            ("ngram_embedding." + key, torch.cat([
                dict(updated)[f"ngram_embedding.shard_{i}.{key}"] for i in range(2)
            ]))
            for key in (["weight"] if kind == "bf16" else ["weight", "weight_scale"])
        ]
    first = [("first." + name, value) for name, value in entries]
    second = [("second." + name, value) for name, value in entries]

    def unchanged():
        assert not worker._weight_update_active
        assert not hasattr(model, "_hcu_ple_update_state")
        for param, original, value in zip(model.parameters(), originals, before, strict=True):
            assert param is original and torch.equal(original, value)

    worker.start_weight_update()
    send(first)
    send([("second." + name, value) for name, value in updated if "shard_0" in name])
    with pytest.raises(ValueError, match="missing"):
        worker.finish_weight_update()
    unchanged()

    worker.start_weight_update()
    send(first + second)
    with pytest.raises(ValueError, match="overlapping"):
        send([("first." + updated[0][0], updated[0][1])])
    unchanged()

    if kind != "bf16":
        for bad in (0, -1, float("nan"), float("inf"), 1e-60, 1e60):
            corrupt = []
            for name, value in second:
                if name.endswith("weight_scale") and "shard_0" not in name:
                    value = value.double()
                    value[36 if whole else 0] = bad  # Only rank 1 owns this row.
                corrupt.append((name, value))
            worker.start_weight_update()
            send(first + corrupt)
            with pytest.raises(ValueError, match="invalid row scales"):
                worker.finish_weight_update()
            unchanged()

    worker.start_weight_update()
    for entry in first + second:
        send([entry])
    assert all(torch.equal(p, v) for p, v in zip(originals, before, strict=True))
    worker.finish_weight_update()
    expected = torch.tensor([9, 13]).repeat_interleave(36)
    if rank is not None:
        expected = expected.chunk(2)[rank]
    for layer in model.children():
        table = layer.ngram_embedding
        assert torch.all(table.weight == expected[:, None])
        if kind != "bf16":
            assert torch.all(table.weight_scale == 0.75)


@pytest.mark.parametrize("kind", ["bf16", "inferred", "explicit"])
@pytest.mark.parametrize("rank", [None, 0, 1])
@pytest.mark.parametrize("all_buffers", [False, True])
def test_ple_worker_hash_buffers(linear_ipc, monkeypatch, tmp_path, kind, rank, all_buffers):
    model, shards = _ple_tables(kind, rank, tmp_path)
    worker, send = _ple_worker(model, monkeypatch)
    # During layerwise loading the module may expose meta placeholders.
    # Retain the actual tensors used by the running engine.
    live = dict(model.named_buffers())
    before = {key: buf.clone() for key, buf in live.items()}
    params = [(p, p.detach().clone()) for p in model.parameters()]

    def bigram_row():
        # Core ple_ngram_ids, current token 5 and preceding token 3.
        m = live["first.layer_multipliers"]
        size = live["first.ngram_heads_vocab_sizes"][0]
        offset = live["first.ngram_heads_offsets"][0]
        return (offset + ((5 * m[0]) ^ (3 * m[1])) % size).item()

    def check_original():
        assert bigram_row() == 13
        for name, value in before.items():
            assert torch.equal(live[name], value)
            if not worker._weight_update_active:
                assert model.get_buffer(name) is live[name]

    changes = [("first.layer_multipliers", _ple_multipliers(model.first, 1235))]
    if all_buffers:
        changes.extend([
            ("first.ngram_heads_vocab_sizes", torch.tensor([31, 35])),
            ("first.ngram_heads_offsets", torch.tensor([0, 32])),
        ])
    first = [("first." + name, value + 1) for name, value in shards]
    second = [("second." + name, value + 1) for name, value in shards]
    if kind == "bf16":
        invalid = [(name, value) for name, value in second if "shard_0" in name]
    else:
        invalid = [(name, value.clone()) for name, value in second]
        dict(invalid)["second.ngram_embedding.shard_1.weight_scale"][0] = 0

    worker.start_weight_update()
    send(first + changes)
    send(invalid)
    check_original()
    with pytest.raises(ValueError, match="missing|invalid row scales"):
        worker.finish_weight_update()
    check_original()
    assert all(torch.equal(p, old) for p, old in params)

    # A valid retry omitting the optional buffers must keep the old hash.
    worker.start_weight_update()
    send(first + second)
    worker.finish_weight_update()
    check_original()
    assert all(torch.equal(p, old + 1) for p, old in params)

    # Hash-only updates can span calls. Omitted buffers keep their values.
    worker.start_weight_update()
    for entry in changes:
        send([entry])
    check_original()
    worker.finish_weight_update()
    assert bigram_row() == 30
    for name, value in (before | dict(changes)).items():
        assert model.get_buffer(name) is live[name]
        assert torch.equal(live[name], value)


@pytest.mark.parametrize("failure", ["duplicate", "shape", "finish"])
def test_ple_worker_hash_abort(linear_ipc, monkeypatch, tmp_path, failure):
    model = _ple_table("inferred", None)
    model.load_weights(_ple_shards(tmp_path, "inferred", None))
    worker, send = _ple_worker(model, monkeypatch)
    live = dict(model.named_buffers())
    before = {name: value.clone() for name, value in live.items()}
    changes = [(name, value + 1) for name, value in before.items()]
    worker.start_weight_update()
    send(changes[:2] if failure == "shape" else changes)
    if failure == "finish":
        engine = worker.weight_transfer_engine
        finish = engine.finish_weight_update

        def fail_after_finalize():
            finish()
            raise RuntimeError("late failure")

        with monkeypatch.context() as patch:
            patch.setattr(engine, "finish_weight_update", fail_after_finalize)
            with pytest.raises(RuntimeError, match="late failure"):
                worker.finish_weight_update()
    elif failure == "duplicate":
        with pytest.raises(ValueError, match="Duplicate"):
            send(changes[:1])
    else:
        with pytest.raises(ValueError, match="Shape mismatch"):
            send([(changes[2][0], changes[2][1][:1])])
    assert not worker._weight_update_active
    for name, value in before.items():
        assert model.get_buffer(name) is live[name]
        assert torch.equal(live[name], value)
    worker.start_weight_update()
    send(changes)
    worker.finish_weight_update()
    for name, value in changes:
        assert torch.equal(live[name], value)


@pytest.mark.parametrize("kind", ["bf16", "inferred", "explicit"])
@pytest.mark.parametrize("rank", [0, 1])
def test_ple_worker_whole_padding(linear_ipc, monkeypatch, tmp_path, kind, rank):
    model = _ple_table(kind, rank, padding=4)
    model.load_weights(_ple_shards(tmp_path, kind, None))
    worker, send = _ple_worker(model, monkeypatch)
    table = model.ngram_embedding
    entries = [("ngram_embedding.weight", torch.full((72, 4), 9, dtype=table.weight.dtype))]
    if kind != "bf16":
        entries.append(("ngram_embedding.weight_scale", torch.full((72, 1), 0.25)))
    for name, value in entries:
        worker.start_weight_update()
        # The Worker must drain the rest of the broadcast before rejecting
        # local-sized tensors sent in place of global checkpoint rows.
        remaining = [entry for entry in entries if entry[0] != name]
        send([(name, value[:36]), *remaining])
        with pytest.raises(ValueError, match="Shape mismatch"):
            worker.finish_weight_update()
        assert not worker._weight_update_active
        assert torch.all(table.weight[:36] == (7 if rank == 0 else 11))
        assert torch.all(table.weight[36:] == -17)
    worker.start_weight_update()
    send(entries)
    worker.finish_weight_update()
    assert torch.all(table.weight[:36] == 9)
    assert torch.all(table.weight[36:] == 0)
    if kind != "bf16":
        assert torch.all(table.weight_scale[:36] == 0.25)
        assert torch.all(table.weight_scale[36:] == 0)


@pytest.mark.parametrize("kind,defect", [("bf16", None), ("bf16", "missing_rows"), ("bf16", "overlap")] + [
    (kind, defect) for kind in ("explicit", "inferred")
    for defect in (None, "missing_scheme", "mixed_scheme", "missing_rows", "missing_scale",
                   "overlap", "consumer")
])
def test_qwen4_ple_host_ipc(pair, linear_ipc, tmp_path, monkeypatch, kind, defect):
    """Real BF16 and INT8 tables, registry, daemon and memfd. Only pinning/UVA need a device."""
    import gc
    from compressed_tensors.quantization import QuantizationArgs
    from vllm import config
    from vllm.models.qwen4_exp.amd import ple_layer
    from vllm.models.qwen4_exp.common import ngram_embedding as embedding
    from vllm.utils import torch_utils
    from hcu_adapter.infra import hcu_config, registry
    from hcu_vllm_das.quantization import qwen4_channel_fp8 as fp8
    from hcu_vllm_das.quantization import qwen4_channel_int8 as int8
    from hcu_vllm_das.qwen4 import ple, ple_loader
    from hcu_vllm_das.strict_preload import host_weights, model as storage

    # Mirror qwen4.model registration without modifying unrelated model classes.
    monkeypatch.setattr(ple_layer, "Qwen4ExpNGramEmbedding", ple_loader.HcuQwen4NGramEmbedding)
    monkeypatch.setattr(embedding.Qwen4ExpPLEEmbeddingMethod, "from_quant_config",
                        staticmethod(ple.from_quant_config))
    monkeypatch.setattr(registry, "_OVERRIDES", registry._OVERRIDES.copy())
    monkeypatch.setattr(hcu_config, "BACKEND_CATALOG", hcu_config.BACKEND_CATALOG.copy())
    original = embedding.Qwen4ExpPLEPinnedHostEmbedding
    monkeypatch.setattr(ple_layer, "Qwen4ExpPLEPinnedHostEmbedding", original)
    monkeypatch.setattr(storage, "_PLE", None)
    group = NS(world_size=1, rank_in_group=0)
    monkeypatch.setattr(embedding, "get_tp_group", lambda: group)
    monkeypatch.setattr(embedding, "get_etp_group", lambda: group)
    monkeypatch.setattr(embedding, "is_uva_available", lambda: True)
    monkeypatch.setattr(ple_loader, "get_current_vllm_config", lambda: pair.runtime)
    for module in (config, fp8, int8, ple):
        monkeypatch.setattr(module, "get_current_vllm_config_or_none", lambda: pair.runtime)
    for module in (torch_utils, fp8, embedding):
        monkeypatch.setattr(module, "get_accelerator_view_from_cpu_tensor", lambda t: t.detach())
    registered = set()

    def register(ptr, size, flags):
        registered.add(ptr)
        return 0

    api = NS(cudaHostRegister=register, cudaHostUnregister=registered.discard)
    monkeypatch.setattr(host_weights, "current_platform", NS(cudart=lambda: api))
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t.data_ptr() in registered)

    # The original allocator is private, so even on CPU it must never be called.
    def private(*args):
        pytest.fail("Qwen4 bypassed the shared host allocator")

    monkeypatch.setattr(original, "allocate_embedding_weight", private)
    shards = _ple_shards(tmp_path, kind, defect)
    pair.runtime.load_config = LoadConfig(load_format="auto")
    pair.runtime.engram_config = NS(cpu_offload=True, compute_hash=lambda: "offload")
    pair.config.dtype = torch.bfloat16
    vars(pair.config.hf_text_config).update(
        ple_layer_ids=[0], ngram_size=3, heads_per_ngram=1, vocab_size=128, eos_token_id=2,
        ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2)
    if kind == "bf16":
        quant = fp8.Qwen4ChannelFp8Config.__new__(fp8.Qwen4ChannelFp8Config)
        monkeypatch.setattr(quant, "get_scheme_dict", lambda *a: None)
    else:
        if kind == "explicit":
            pair.config.hf_text_config.ple_embedding_dtype = "int8"
        quant = int8.Qwen4ChannelInt8Config.__new__(int8.Qwen4ChannelInt8Config)
        scheme = dict(
            weights=QuantizationArgs(num_bits=8, type="int", strategy="channel", dynamic=False),
            input_activations=QuantizationArgs(num_bits=8, type="int", strategy="token", dynamic=True),
            format="int-quantized",
        )

        def scheme_for(layer, name):
            if name.endswith(".shard_1"):
                if defect == "missing_scheme" or (defect == "consumer" and phases):
                    return None
                if defect == "mixed_scheme":
                    return dict(scheme, format="float-quantized")
            return scheme

        monkeypatch.setattr(quant, "get_scheme_dict", scheme_for)
        if kind == "explicit":
            # A normal disk load keeps the compatibility checkpoint ledger.
            method = ple.from_quant_config(quant, "model.layers.0.ple.ple_embedding.ngram_embedding",
                                           "int8", split_ngram_parts=2)
            assert type(method) is ple.Qwen4ExpPLEPerRowEmbeddingMethod
    phases = []

    def create(cfg):
        storage.check_ple_owner()
        layer = ple_layer.Qwen4ExpNGramEmbedding(
            cfg.hf_text_config, 8, 0, 8, "model.layers.0.ple.ple_embedding", "ple",
            quant_config=quant, params_dtype=cfg.dtype)
        phases.append(layer.ngram_embedding.weight.device.type)
        return layer

    def process(layer, cfg, device):
        table = layer.ngram_embedding
        expected = fp8.Qwen4Bf16PleMethod if kind == "bf16" else embedding.Qwen4ExpPLEPerRowEmbeddingMethod
        assert type(table.quant_method) is expected
        table.quant_method.process_weights_after_loading(table)

    def load(model, cfg):
        model.load_weights(shards)

    linear_ipc(create, load)
    for module in (daemon.native, ipc_loader.native):
        monkeypatch.setattr(module, "process_weights_after_loading", process)
    if defect not in (None, "consumer"):
        reason = "uniform channelwise" if defect.endswith("scheme") else "missing"
        if defect == "overlap":
            reason = "overlapping"
        with pytest.raises(ValueError, match=reason):
            pair.start(mode="zero_copy")
        gc.collect()
        assert not registered
        return
    owner, client = pair.start(mode="zero_copy")
    if defect == "consumer":
        with pytest.raises(ValueError, match="uniform channelwise"):
            client.load_model(pair.runtime, pair.config)
        owner.model = None
        gc.collect()
        assert not registered and client._cache_key is None
        return
    source = owner.model.ngram_embedding
    assert source._host_weight_producer and host_weights.get_host_weight_handle(source.weight)
    target = client.load_model(pair.runtime, pair.config).ngram_embedding
    assert phases == ["cpu", "meta"]
    assert target._host_weight_consumer and len(registered) == (2 if kind == "bf16" else 4)
    if kind != "bf16":
        assert host_weights.get_host_weight_handle(source.weight_scale)
        assert target.weight.dtype == torch.int8 and target.weight_scale.shape == (72, 1)
        assert target.quant_method._uva_weight_scale.data_ptr() == target.weight_scale.data_ptr()
        assert torch.all(target.weight_scale == 0.5)
        source.weight_scale.data[0, 0] = 0.25
        assert target.quant_method._uva_weight_scale[0, 0].item() == 0.25
    assert target._uva_weight.data_ptr() == target.weight.data_ptr() != source.weight.data_ptr()
    assert torch.all(target.weight[:36] == 7) and torch.all(target.weight[36:] == 11)
    source.weight.data[0, 0] = 9
    assert target._uva_weight[0, 0].item() == 9
    owner.model = None
    del target, source
    gc.collect()
    assert not registered
    monkeypatch.setattr(ple_loader.HcuQwen4NGramEmbedding, "_pinned_embedding_cls",
                        staticmethod(lambda: original))
    with pytest.raises(RuntimeError, match="PLE consumer changed owner"):
        storage.check_ple_owner()


@pytest.mark.parametrize("origin", ["copy", "fallback"])
@pytest.mark.parametrize("before,after", [
    ("auto", "auto"), ("aiter", "aiter"), ("auto", "aiter"), ("aiter", "auto"),
])
def test_draft_kernel_override(pair, tables, monkeypatch, origin, before, after):
    from dataclasses import dataclass
    from vllm.config import SpeculativeConfig
    from hcu_adapter import model_load
    from hcu_adapter.bridges import vllm_model_load as bridge
    from hcu_vllm_das.strict_preload import activation

    @dataclass
    class Runtime:
        kernel_config: KernelConfig

    class Draft(NS):
        apply_draft_overrides = SpeculativeConfig.apply_draft_overrides

    monkeypatch.setattr(model_load._mutation_guards, "callbacks", {})
    bridge.register_model_mutation_guard(activation.ENTRY, activation._guard_shared_weights)
    target = Runtime(KernelConfig(moe_backend="auto"))
    spec = Draft(draft_model_config=pair.config, moe_backend=before,
                 attention_backend=None, kv_cache_dtype=None)
    pair.runtime.speculative_config = spec
    pair.runtime.kernel_config = spec.apply_draft_overrides(target).kernel_config
    _, client = pair.start(fmt="pt", draft=True, fallback=origin == "fallback")
    if origin == "fallback":
        monkeypatch.setattr(client, "_connect", _offline)
    model = client.load_model(pair.runtime, pair.config)
    worker = NS(model_runner=NS(get_model=lambda: torch.nn.Module(), get_draft_model=lambda: model),
                speculative_config=spec, vllm_config=target)
    spec.moe_backend = after

    def write():
        bridge.dispatch_model_mutation(worker, operation="start_weight_update", role="draft")
        model.first.data.fill_(7)

    if before == after:
        write()
        assert model.first.item() == 7
    else:
        with pytest.raises(bridge.ModelMutationError, match="quantization"):
            write()
        assert model.first.item() == 2
    assert target.kernel_config.moe_backend == "auto"


@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("mode", ["copy", "zero_copy"])
@pytest.mark.parametrize("change", ["same", "tp", "mean", "runner", "pp_rank", "tp_size"])
def test_tower_reload(pair, tables, monkeypatch, fresh, mode, change):
    from vllm.config.multimodal import MultiModalConfig
    from vllm.model_executor.layers.fusion import mm_input_norm as norm

    monkeypatch.setattr(ipc_loader, "model_parallel_is_initialized", lambda: True)
    processor = dict(image_mean=[0.25] * 3, image_std=[0.2] * 3)
    monkeypatch.setattr(norm, "get_processor_config", lambda *a, **kw: processor)
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: pair.runtime)
    monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: NS(world_size=2, rank_in_group=1))
    pair.runtime.parallel_config.pipeline_parallel_size = 2
    cfg = pair.config
    cfg.hf_image_processor_config = {}
    cfg.hf_text_config.num_hidden_layers = 4
    cfg.multimodal_config = MultiModalConfig(mm_device_do_normalize=True, mm_encoder_tp_mode="weights")
    _, initial = pair.start(fmt="pt", rank=1)
    model = initial.load_model(pair.runtime, cfg)
    _, client = pair.start(fmt="pt", rank=1, mode=mode)
    if not fresh:
        client.load_weights(model, cfg)
    model.first.data.fill_(7)
    rebuild = daemon.TensorEntry.rebuild
    opened = []

    def drift(entry, index):
        result = rebuild(entry, index)
        opened.append(entry)
        if change == "tp":
            cfg.multimodal_config.mm_encoder_tp_mode = "data"
        elif change == "mean":
            processor["image_mean"][0] = 0.5
        elif change == "runner":
            pair.runtime.use_v2_model_runner = True
        elif change == "pp_rank":
            monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: NS(world_size=2, rank_in_group=0))
        elif change == "tp_size":
            monkeypatch.setattr(ipc_loader, "get_tensor_model_parallel_world_size", lambda: 2)
        return result

    monkeypatch.setattr(daemon.TensorEntry, "rebuild", drift)
    if change == "same":
        client.load_weights(model, cfg)
        assert model.first.item() == 2
    else:
        with pytest.raises(CacheConfigMismatchError, match="Multimodal layout|PP tower|PP layer|tp_size"):
            client.load_weights(model, cfg)
        assert model.first.item() == 7
    assert opened


@pytest.mark.parametrize("stage", ["publish", "export"])
def test_tower_runner_drift_on_producer(pair, tables, monkeypatch, stage):
    from vllm.config.multimodal import MultiModalConfig

    monkeypatch.setattr(ipc_loader, "get_pp_group", lambda: NS(world_size=2, rank_in_group=1))
    pair.runtime.parallel_config.pipeline_parallel_size = 2
    pair.config.hf_text_config.num_hidden_layers = 4
    pair.config.multimodal_config = MultiModalConfig(mm_device_do_normalize=False)
    if stage == "publish":
        pair.runtime.load_config = LoadConfig(load_format="pt")
        owner = daemon.WeightCacheDaemon(pair.runtime, 1, 0, "unused")
        monkeypatch.setattr(daemon.native, "process_weights_after_loading",
                            lambda *a: setattr(owner.vllm_config, "use_v2_model_runner", True))
        with pytest.raises(RuntimeError, match="skip_pp_tower"):
            owner.get_model()
    else:
        owner, client = pair.start(fmt="pt", rank=1)
        owner.vllm_config.use_v2_model_runner = True
        with pytest.raises(CacheConfigMismatchError, match="skip_pp_tower"):
            client.load_model(pair.runtime, pair.config)


@pytest.fixture
def dp_ple(pair, linear_ipc, tmp_path, monkeypatch):
    from hcu_vllm_das.quantization.qwen4_channel_fp8 import Qwen4Bf16PleMethod
    from vllm.config.engram import EngramConfig
    from vllm.models.qwen4_exp.amd import ple_layer
    from vllm.models.qwen4_exp.common import ngram_embedding as embedding

    torch.save({}, tmp_path / "model.bin")
    cfg = pair.config
    cfg.is_moe = True
    cfg.dtype = torch.bfloat16
    vars(cfg.hf_text_config).update(
        ple_layer_ids=[0], ngram_size=3, heads_per_ngram=1, vocab_size=128, eos_token_id=2,
        ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=8)
    pair.runtime.engram_config = EngramConfig(cpu_offload=False, embedding_across_dp=True)
    vars(pair.runtime.parallel_config).update(data_parallel_size=2, data_parallel_rank=0, nnodes=1)
    group = NS(world_size=2, rank_in_group=0)
    monkeypatch.setattr(daemon.native, "replace", lambda obj, **kw: NS(**(vars(obj) | kw)))
    monkeypatch.setattr(ipc_loader, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(ipc_loader, "get_dp_group", lambda: group)
    monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: pair.runtime)
    monkeypatch.setattr(embedding, "get_tp_group", lambda: NS(world_size=1, rank_in_group=0))
    monkeypatch.setattr(embedding, "get_etp_group", lambda: copy.copy(group))
    monkeypatch.setattr(ple_layer, "get_current_vllm_config", lambda: pair.runtime)

    def create(config):
        quant = NS(get_embedding_method=lambda *a: Qwen4Bf16PleMethod())
        return ple_layer.Qwen4ExpNGramEmbedding(
            config.hf_text_config, 8, 0, 8, "ple", "ple", quant_config=quant, params_dtype=cfg.dtype)

    def load(model, config):
        table = model.ngram_embedding
        rows = torch.arange(72, dtype=cfg.dtype).view(-1, 1).expand(72, 4)
        table.weight_loader(table.weight, rows)

    linear_ipc(create, load)
    return group


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("origin", ["copy", "fallback"])
@pytest.mark.parametrize("stage", ["same", "fresh", "cached", "rebuild", "size", "worker"])
def test_dp_ple_reload(pair, dp_ple, monkeypatch, rank, origin, stage):
    from hcu_adapter import model_load
    from hcu_adapter.bridges import vllm_model_load as bridge
    from hcu_vllm_das.strict_preload import activation

    dp_ple.rank_in_group = rank
    _, loader = pair.start(rank=rank, dp_rank=rank, fallback=origin == "fallback")
    if origin == "fallback":
        monkeypatch.setattr(loader, "_connect", _offline)
    model = loader.load_model(pair.runtime, pair.config)
    table = model.ngram_embedding
    assert table.shard_indices.org_vocab_start_index == 36 * rank
    assert table.weight.shape == (36, 4)
    expected = torch.arange(36 * rank, 36 * (rank + 1), dtype=torch.bfloat16)
    assert torch.equal(table.weight[:, 0], expected)
    table.weight.data.fill_(-1)
    if stage == "worker":
        monkeypatch.setattr(model_load._mutation_guards, "callbacks", {})
        bridge.register_model_mutation_guard(activation.ENTRY, activation._guard_shared_weights)
        worker = NS(model_runner=NS(get_model=lambda: model), vllm_config=pair.runtime)
        dp_ple.rank_in_group = 1 - rank
        with pytest.raises(bridge.ModelMutationError, match="dp_rank"):
            bridge.dispatch_model_mutation(worker, operation="reload_weights", role="target")
        return
    if stage == "fresh":
        dp_ple.rank_in_group = 1 - rank
    if origin == "fallback" or stage == "fresh":
        active = dp_ple.rank_in_group
        _, loader = pair.start(rank=active, dp_rank=active)
        if stage in ("cached", "size"):
            loader.load_weights(model, pair.config)
            table.weight.data.fill_(-1)
    if stage == "same":
        loader.load_weights(model, pair.config)
        assert torch.equal(table.weight[:, 0], expected)
        return
    if stage == "cached":
        dp_ple.rank_in_group = 1 - rank
    elif stage == "size":
        dp_ple.world_size = 4
    if stage == "rebuild":
        rebuild = daemon.TensorEntry.rebuild

        def drift(entry, index):
            tensor = rebuild(entry, index)
            dp_ple.rank_in_group = 1 - rank
            return tensor

        monkeypatch.setattr(daemon.TensorEntry, "rebuild", drift)
    else:
        monkeypatch.setattr(loader, "_request_state", lambda *a, **kw: pytest.fail("GET_STATE"))
    with pytest.raises(CacheConfigMismatchError, match="dp_rank|dp_size"):
        loader.load_weights(model, pair.config)
    assert torch.all(table.weight == -1)


@pytest.mark.parametrize("stage", ["retry", "export", "standalone", "mapping"])
def test_dp_ple_placement(pair, dp_ple, monkeypatch, stage):
    monkeypatch.setattr(daemon, "model_parallel_is_initialized", lambda: True)
    producer = copy.copy(dp_ple)
    monkeypatch.setattr(daemon, "get_dp_group", lambda: producer)
    owner, client = pair.start()
    if stage == "standalone":
        model = client.load_model(pair.runtime, pair.config)
        monkeypatch.setattr(ipc_loader, "model_parallel_is_initialized", lambda: False)
        monkeypatch.setattr(ipc_loader, "get_dp_group", lambda: pytest.fail("no groups"))
        monkeypatch.setattr(ipc_loader, "get_current_vllm_config_or_none", lambda: None)
        model.ngram_embedding.weight.data.fill_(-1)
        client.load_weights(model, pair.config)
        assert model.ngram_embedding.weight[0, 0].item() == 0
    elif stage == "mapping":
        request = client._request_state

        def drift(*args, **kw):
            state = request(*args, **kw)
            dp_ple.rank_in_group = 1
            return state

        monkeypatch.setattr(client, "_request_state", drift)
        with pytest.raises(CacheConfigMismatchError, match="dp_rank"):
            client.load_model(pair.runtime, pair.config)
        assert client._cache_key is None
    elif stage == "retry":
        producer.world_size = 4
        with pytest.raises(RuntimeError, match="dp_size"):
            owner.get_model()
    else:
        producer.rank_in_group = 1
        with pytest.raises(CacheConfigMismatchError, match="dp_rank"):
            client.load_model(pair.runtime, pair.config)
