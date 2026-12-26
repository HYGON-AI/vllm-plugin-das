# SPDX-License-Identifier: Apache-2.0
"""v0.36 native CSA and per-expert checkpoint contracts."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hcu_vllm_das import step5_csa as csa


@pytest.mark.parametrize("projection,target,shard", [
    ("gate", "w13", "w1"), ("up", "w13", "w3"), ("down", "w2", "w2"),
])
@pytest.mark.parametrize("suffix", ["weight", "weight_scale", "weight_packed", "weight_shape"])
def test_stream_split_experts(projection, target, shard, suffix):
    param = NS(weight_loader=Mock())
    model = NS(get_parameter=Mock(return_value=param))
    tensor = object()
    full = f"layers.4.moe.experts.213.{projection}_proj.{suffix}"
    dest = f"layers.4.moe.experts.routed_experts.{target}_{suffix}"
    rest = [("layers.4.moe.gate_proj.weight", object()), ("norm.weight", object())]
    module = NS(is_pp_missing_parameter=lambda name, _: name.startswith("layers.2."))

    def upstream(owner, stream):
        assert owner is model and list(stream) == rest
        return {"norm.weight"}

    loaded = csa._load_split(module, upstream, model, iter([
        (full.replace("layers.4.", "layers.2."), tensor), (full, tensor), *rest,
    ]))
    assert loaded == {"norm.weight", dest}
    model.get_parameter.assert_called_once_with(dest)
    param.weight_loader.assert_called_once_with(
        param, tensor, dest, shard_id=shard, expert_id=213,
    )


def test_draft_aliases_are_local_and_idempotent():
    base = "model.layers.92."
    explicit = base + "mtp_block.self_attn.o_proj"
    regex = r"re:.*model\.layers\.\d+\.mlp"
    targets = {
        base + "mlp.down_proj": 1,
        base + "self_attn.o_proj": 2,
        explicit: 3,
        regex: 4,
        base + "shared_head.head": 5,
    }
    cfg = NS(target_scheme_map=dict(targets), ignore=[base + "self_attn.k_proj"])
    csa._map_draft(cfg)
    csa._map_draft(cfg)
    assert cfg.target_scheme_map == {**targets, base + "mtp_block.mlp.down_proj": 1}
    assert cfg.ignore == [base + "self_attn.k_proj", base + "mtp_block.self_attn.k_proj"]


def test_disabled_does_not_watch_modules(monkeypatch):
    watch = Mock()
    monkeypatch.setattr(csa.hcu_env, "vllm_custom_ops_allowed", lambda: False)
    monkeypatch.setattr(csa.post_import, "on_module_loaded", watch)
    csa.install()
    watch.assert_not_called()


def test_validate_preserves_checks_and_upstream_priority(monkeypatch):
    native = Mock()
    layer = NS(_validate_sparse=native, use_rope=True, head_dim=192,
               total_num_heads=64, total_num_kv_heads=4)
    module = NS(
        Step5Attention=layer, get_cdna_version=lambda: 0, load_step5_weights=Mock(),
        torch=NS(bfloat16="bf16"), kv_cache_dtype_str_to_dtype=lambda cache, _: cache,
        get_step5_sparse_config=lambda _: NS(sparse_indexer_num_heads=16, index_tp_size=4),
        get_tensor_model_parallel_world_size=lambda: 8,
        validate_parallel_geometry=Mock(), verify_kv_transfer_compatibility=Mock(),
        rocm_aiter_ops=NS(is_shuffle_kv_cache_enabled=lambda: False),
    )
    cfg = NS(cache_config=NS(cache_dtype="bf16"), model_config=NS(hf_config=object()),
             parallel_config=NS(use_ubatching=False))
    monkeypatch.setattr(csa.hcu_env, "arch_name", lambda: "gfx936")
    csa._bind_model(module)
    check = layer._validate_sparse
    csa._bind_model(module)
    assert layer._validate_sparse is check
    check(layer, cfg)
    module.verify_kv_transfer_compatibility.assert_called_once_with(cfg)
    module.validate_parallel_geometry.assert_called_once_with(
        total_num_heads=64, total_num_kv_heads=4, indexer_num_heads=16, index_tp_size=4, tp_size=8,
    )
    cfg.cache_config.cache_dtype = "fp8_e4m3"
    with pytest.raises(NotImplementedError):
        check(layer, cfg)
    monkeypatch.setattr(csa.hcu_env, "arch_name", lambda: "gfx938")
    check(layer, cfg)
    cfg.parallel_config.use_ubatching = True
    with pytest.raises(ValueError, match="microbatching"):
        check(layer, cfg)
    module.get_cdna_version = lambda: 3
    check(layer, cfg)
    native.assert_called_once_with(layer, cfg)
