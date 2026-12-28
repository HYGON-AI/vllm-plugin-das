# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for strict cache identity and native SlimQuant admission."""
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.config import CacheConfig, LoadConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.preload.protocol import (
    CacheConfigMismatchError, UnsupportedQuantForIPCError, check_ipc_quant_support,
)
from hcu_vllm_das.strict_preload import daemon, ipc_loader
from hcu_vllm_das.strict_preload.protocol import WeightCacheKey, WeightCacheState


def config(path, **mm):
    if mm and not (path / "model.bin").exists():
        torch.save({"w": torch.ones(1)}, path / "model.bin")
    return NS(model=str(path), hf_config=NS(), hf_text_config=NS(num_hidden_layers=32),
              dtype=torch.bfloat16, revision=None, quantization=None,
              quantization_config=None, hf_image_processor_config={},
              multimodal_config=MultiModalConfig(**mm) if mm else None)


def key(model, **kwargs):
    return WeightCacheKey.from_model_config(model, 1, 0, cache_config=CacheConfig(), **kwargs)


def test_device_norm_identity(tmp_path, monkeypatch):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fusion import mm_input_norm as norm

    processor = dict(image_mean=[0.2] * 3, image_std=[0.3] * 3, rescale_factor=0.1)
    monkeypatch.setattr(norm, "get_processor_config", lambda *a, **kw: processor)
    host = config(tmp_path, mm_device_do_normalize=False)
    device = config(tmp_path, mm_device_do_normalize=True)
    assert not list(norm.build_mm_input_norm(host).buffers())
    with set_current_vllm_config(VllmConfig()):
        producer = norm.build_mm_input_norm(device)
        with torch.device("meta"):
            consumer = norm.build_mm_input_norm(device)

    # Map actual non-persistent buffers through Core's IPC consumer. Without
    # the guard a missing buffer would be materialized from empty storage.
    loader = ipc_loader.IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._config = NS(device_config=NS(device="cpu"))
    entries, aliases = daemon.export_entries(producer)
    assert set(entries) == {"weight", "bias"}
    with pytest.raises(RuntimeError, match="normalization buffers"):
        loader._apply_entries(consumer, WeightCacheState({}, {}, {}), 0)
    loader._apply_entries(consumer, WeightCacheState(entries, aliases, {}), 0)
    assert torch.equal(consumer.weight, producer.weight)
    assert torch.equal(consumer.bias, producer.bias)
    assert torch.isfinite(consumer.weight).all() and torch.isfinite(consumer.bias).all()
    before = key(device)
    assert key(host).mismatched_fields(before)
    assert before == key(device)
    for field, value in (("image_mean", [0.5] * 3), ("image_std", [0.9] * 3),
                         ("rescale_factor", 0.2), ("do_normalize", False)):
        old = processor.get(field)
        processor[field] = value
        assert before.mismatched_fields(key(device))
        if old is None:
            del processor[field]
        else:
            processor[field] = old


@pytest.mark.parametrize("rank", [0, 1])
def test_pp_model_runner_layout(tmp_path, rank):
    model = config(tmp_path, mm_device_do_normalize=False)
    placement = dict(pp_size=2, pp_rank=rank)
    first = key(model, use_v2_model_runner=False, **placement)
    other = key(model, use_v2_model_runner=True, **placement)
    assert bool(first.mismatched_fields(other)) == (rank == 1)
    assert other == key(model, use_v2_model_runner=True, **placement)
    if rank == 1:
        loader = ipc_loader.IpcModelLoader(LoadConfig(load_format="ipc_cache"))
        loader._cache_key, loader._config = first, NS(use_v2_model_runner=True)
        with pytest.raises(CacheConfigMismatchError, match="PP tower"):
            loader.load_weights(torch.nn.Module(), model)


def test_auto_matches_core_when_directory_changes(tmp_path):
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    loader = DefaultModelLoader(LoadConfig(load_format="auto"))
    cfg = config(tmp_path)
    weights = {"w": torch.ones(1)}
    torch.save(weights, tmp_path / "weights.bin")
    loader._prepare_weights(str(tmp_path), None, None, True, None)
    for name in ("model.safetensors", "consolidated.safetensors"):
        save_file(weights, tmp_path / name)
    _, files, _, _ = loader._prepare_weights(str(tmp_path), None, None, True, None)
    for path in sorted(tmp_path.glob("*.safetensors")):
        before = key(cfg)
        save_file(weights, tmp_path / "new")
        (tmp_path / "new").replace(path)
        assert (before != key(cfg)) == (str(path) in files)


def test_explicit_pt_identity(tmp_path):
    pt, binary = tmp_path / "w.pt", tmp_path / "w.bin"
    for path in (pt, binary):
        torch.save({"weight": torch.ones(3)}, path)
    cfg = config(tmp_path)
    auto = key(cfg)
    forced = key(cfg, load_format="pt")
    assert forced.checkpoint != auto.checkpoint
    torch.save({"weight": torch.zeros(3)}, tmp_path / "new")
    (tmp_path / "new").replace(pt)
    assert auto == key(cfg)
    assert forced.mismatched_fields(key(cfg, load_format="pt")) == ["checkpoint"]


@pytest.mark.parametrize("arch,host,meta_map,rejected", [
    ("gfx936", True, False, True),
    ("gfx936", True, True, True),
    ("gfx936", False, True, False),
    ("gfx938", True, True, False),
])
def test_native_legacy_moec_before_load(monkeypatch, arch, host, meta_map, rejected):
    from hcu_vllm_das import slimquant_legacy_moec as legacy
    from hcu_vllm_das import slimquant_packed_aiter as packed

    parallel = NS(use_ep=True, ep_size=8, tp_size=1, dp_size=1, enable_eplb=False,
                  all2all_backend="allgather_reducescatter")
    moe = NS(moe_parallel_config=parallel, num_local_experts=32, num_experts=256,
             experts_per_token=8, in_dtype=torch.bfloat16, max_num_tokens=16384,
             activation="silu", is_act_and_mul=True, moe_backend="aiter")
    monkeypatch.setattr(packed, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(packed.lifecycle, "check_health", lambda: None)
    monkeypatch.setattr(legacy, "qualified_host", lambda: host)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: NS(gcnArchName=arch))
    layer = torch.nn.Module()
    layer.expert_map = torch.tensor(list(range(32)) + [-1] * 224)
    if meta_map:
        layer.expert_map = layer.expert_map.to("meta")
    layer.quant_method = method = packed.SlimQuantPackedAiterExperts(moe)
    with torch.device("meta"):
        method.create_weights(layer, 32, 7168, 2048, torch.bfloat16, weight_loader=lambda: None)
    if rejected:
        with pytest.raises(UnsupportedQuantForIPCError):
            check_ipc_quant_support(layer)
    else:
        check_ipc_quant_support(layer)


@pytest.mark.parametrize("change", ["runner", "norm", "processor"])
def test_incompatible_tower_never_exports(monkeypatch, tmp_path, change):
    from vllm.model_executor.layers.fusion import mm_input_norm as norm

    processor = dict(image_mean=[0.1] * 3, image_std=[0.2] * 3)
    monkeypatch.setattr(norm, "get_processor_config", lambda *a, **kw: processor)
    model = config(tmp_path, mm_device_do_normalize=change != "runner")
    placement = dict(pp_size=2, pp_rank=1)
    producer = key(model, **placement)
    if change == "processor":
        processor["image_std"] = [0.5] * 3
    if change == "norm":
        model.multimodal_config.mm_device_do_normalize = False
    consumer = key(model, use_v2_model_runner=change == "runner", **placement)
    owner = object.__new__(daemon.WeightCacheDaemon)
    owner.model_config = model
    owner.model = torch.nn.Module()
    replies = []
    monkeypatch.setattr(daemon, "send_msg", lambda sock, msg: replies.append(msg))
    monkeypatch.setattr(daemon, "export_entries", lambda model: pytest.fail("unexpected export"))
    for left, right in ((producer, consumer), (consumer, producer)):
        owner.cache_key = left
        owner._handle_get_state(None, dict(cache_key=right, mode="zero_copy"))
        assert replies[-1]["status"] == "mismatch"
        assert replies[-1]["fields"] == [
            "skip_pp_tower" if change == "runner" else "multimodal_layout"
        ]


def test_unsupported_checkpoint_format_fails_closed(tmp_path):
    with pytest.raises(CacheConfigMismatchError, match="Unsupported strict IPC"):
        key(config(tmp_path), load_format="custom")
    torch.save({"weight": torch.ones(3)}, tmp_path / "other.bin")
    with pytest.raises(CacheConfigMismatchError, match="No pt checkpoint"):
        key(config(tmp_path), load_format="pt")


def test_pp_key_uses_effective_range_and_total(tmp_path, monkeypatch):
    from vllm import envs

    cfg = config(tmp_path)
    torch.save({"w": torch.ones(1)}, tmp_path / "model.bin")
    monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", None)
    first = key(cfg, pp_size=2, pp_rank=0)
    assert first.pp_layers == (32, 0, 16)
    monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "16,16")
    assert first == key(cfg, pp_size=2, pp_rank=0)
    monkeypatch.setitem(vars(envs), "VLLM_PP_LAYER_PARTITION", "16,17")
    cfg.get_total_num_hidden_layers = lambda: 33
    larger = key(cfg, pp_size=2, pp_rank=0)
    assert larger.pp_layers == (33, 0, 16)
    assert first.mismatched_fields(larger) == ["pp_layers"]


@pytest.mark.parametrize("operation,role", [
    ("reload_weights", "target"), ("start_weight_update", "target"),
    ("start_weight_update", "draft"),
])
def test_packed_preflight_rejects_only_active_role(operation, role):
    from hcu_vllm_das import slimquant_packed_aiter as packed

    target, draft = torch.nn.Sequential(torch.nn.Identity()), torch.nn.Sequential(torch.nn.Identity())
    worker = NS(get_model=lambda: target, get_draft_model=lambda: draft)
    context = NS(worker=worker, operation=operation, role=role)
    selected, other = (draft, target) if role == "draft" else (target, draft)
    method = packed.SlimQuantPackedAiterExperts.__new__(packed.SlimQuantPackedAiterExperts)
    other[0].quant_method = method
    packed._guard_packed_weights(context)
    selected[0].quant_method = method
    with pytest.raises(NotImplementedError, match="restart"):
        packed._guard_packed_weights(context)
