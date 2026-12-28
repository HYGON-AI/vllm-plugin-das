# SPDX-License-Identifier: Apache-2.0
"""Standard text-only DFly target: native CPU hint, unchanged GPU math."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CompilationMode, CUDAGraphMode


def config(capacity=64):
    cfg = NS(
        model_config=NS(
            hf_config=NS(model_type="hy_v4", hy4_standard_vl=True),
            dtype=torch.bfloat16,
            enforce_eager=False,
            is_multimodal_model=True,
            multimodal_config=NS(get_limit_per_prompt=lambda kind: 0),
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=16,
            data_parallel_rank=0,
            enable_expert_parallel=True,
            all2all_backend="deepep_low_latency",
            enable_dbo=False,
            enable_eplb=False,
            enable_elastic_ep=False,
        ),
        compilation_config=NS(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
        speculative_config=NS(
            method="dfly", enforce_eager=True, draft_model_config=NS(enforce_eager=True)
        ),
        cache_config=NS(cache_dtype="auto"),
        use_v2_model_runner=True,
        lora_config=None,
        attention_config=NS(hisparse_config=None),
        scheduler_config=NS(max_num_batched_tokens=capacity),
        kv_transfer_config=NS(
            kv_connector="MooncakeConnector",
            kv_connector_module_path="hcu_vllm_das.hy4_pcp_mooncake",
            kv_role="kv_consumer",
        ),
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    moe = NS(
        num_experts=256,
        num_logical_experts=256,
        num_local_experts=16,
        experts_per_token=8,
        hidden_dim=6144,
        intermediate_size_per_partition=2048,
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        has_bias=False,
        is_lora_enabled=False,
        apply_router_weight_on_input=False,
        moe_parallel_config=NS(
            tp_size=1,
            dp_size=16,
            pcp_size=1,
            ep_size=16,
            use_ep=True,
            all2all_backend="deepep_low_latency",
        ),
    )
    return (
        cfg,
        moe,
        NS(gemm1_clamp_limit=10.0),
        NS(max_num_tokens_per_rank=lambda: capacity, num_dispatchers=lambda: 16),
    )


def policy(monkeypatch):
    from hcu_vllm_das import hy4_ll_experts as owned

    for key in [
        "VLLM_HCU_USE_CUSTOM_OPS",
        "HCU_VLLM_HY4_LL_TUNING",
        "HCU_VLLM_HY4_STANDARD_DECODE_GRAPH",
        "VLLM_USE_BREAKABLE_CUDAGRAPH",
    ]:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(owned, "_device_arch", lambda: "gfx938")
    return owned


@pytest.mark.parametrize("capacity", [32, 64, 128, 256])
def test_factory_keeps_native_math_with_private_launch_hint(monkeypatch, capacity):
    owned = policy(monkeypatch)
    cfg, moe, quant, prepare = config(capacity)
    from hcu_vllm_das.moe import hy4_native_activation
    persistent_calls = []
    def persistent(value, counts, *, limit):
        persistent_calls.append((value, counts, limit))
        return 'q', 's'
    monkeypatch.setattr(hy4_native_activation, 'quantize', persistent)
    monkeypatch.setattr(owned, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(
        owned.HcuCTMaskedExperts,
        "__init__",
        lambda self, *a: setattr(self, "received", a),
    )
    weights = object()
    calls = []
    def clamp(value, **kwargs):
        calls.append((value, kwargs))
        return 'q', 's'
    ops = NS(clamp_quant_ep=clamp, gemm_masked=object())
    obj = owned.make_ll_experts(moe, quant, weights, ops, prepare)
    assert type(obj).__name__ == "NativeExpectedMMaskedExperts"
    assert obj.received[:3] == (moe, quant, weights)
    assert obj.received[4:] == (capacity, 16)
    private = obj.received[3]
    assert private is not ops and ops.clamp_quant_ep is clamp
    assert private.gemm_masked is ops.gemm_masked
    value, counts = object(), object()
    for hint in (32, 128, 512, 1152):
        assert private.clamp_quant_ep(
            value, limit=10., mask_m=counts, expect_m=hint) == ('q', 's')
        assert persistent_calls[-1] == (value, counts, 10.)
        assert not calls
        assert private.clamp_quant_ep(
            value, limit=5., mask_m=counts, expect_m=hint) == ('q', 's')
        assert calls[-1] == (value, dict(
            limit=5., mask_m=counts, expect_m=min(hint, 128)))
        calls.clear()


@pytest.mark.parametrize(
    "vector,want",
    [
        (None, 1024),
        ([0] * 16, 64),
        ([1] * 16, 64),
        ([64] * 16, 64),
        ([128] * 16, 64),
        ([4096] * 16, 1024),
    ],
)
def test_actual_core_estimator_floor_and_missing_metadata(monkeypatch, vector, want):
    owned = policy(monkeypatch)
    from vllm.forward_context import (
        DPMetadata,
        ForwardContext,
        override_forward_context,
    )

    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        dp_metadata=None
        if vector is None
        else DPMetadata(torch.tensor(vector, dtype=torch.int32)),
    )
    obj = owned.NativeExpectedMMaskedExperts.__new__(owned.NativeExpectedMMaskedExperts)
    with override_forward_context(context):
        assert obj.expected_m(256, 1024, 8) == want


@pytest.mark.parametrize(
    "change",
    [
        "image",
        "draft",
        "eager",
        "graph",
        "cache",
        "lora",
        "hisparse",
        "pcp",
        "dp",
        "backend",
        "eplb",
        "dbo",
        "experts",
        "hidden",
        "capacity",
        "arch",
    ],
)
def test_unqualified_standard_scope_remains_native(monkeypatch, change):
    owned = policy(monkeypatch)
    cfg, moe, quant, prepare = config()
    if change == "image":
        cfg.model_config.multimodal_config.get_limit_per_prompt = lambda kind: 1
    elif change == "draft":
        cfg.model_config.hf_config = NS(model_type="hy_v4_dfly")
    elif change == "eager":
        cfg.model_config.enforce_eager = True
    elif change == "graph":
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    elif change == "cache":
        cfg.cache_config.cache_dtype = "fp8_ds_mla"
    elif change == "lora":
        cfg.lora_config = object()
    elif change == "hisparse":
        cfg.attention_config.hisparse_config = object()
    elif change == "pcp":
        cfg.parallel_config.prefill_context_parallel_size = 2
    elif change == "dp":
        cfg.parallel_config.data_parallel_size = 8
    elif change == "backend":
        moe.moe_parallel_config.all2all_backend = "deepep_high_throughput"
    elif change == "eplb":
        cfg.parallel_config.enable_eplb = True
    elif change == "dbo":
        cfg.parallel_config.enable_dbo = True
    elif change == "experts":
        moe.num_experts = 272
    elif change == "hidden":
        moe.hidden_dim = 7168
    elif change == "capacity":
        cfg.scheduler_config.max_num_batched_tokens = 32
    elif change == "arch":
        monkeypatch.setattr(owned, "_device_arch", lambda: "gfx936")
    monkeypatch.setattr(owned, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(owned.HcuCTMaskedExperts, "__init__", lambda self, *a: None)
    assert (
        type(owned.make_ll_experts(moe, quant, object(), object(), prepare))
        is owned.HcuCTMaskedExperts
    )


@pytest.mark.parametrize("key", ["VLLM_HCU_USE_CUSTOM_OPS", "HCU_VLLM_HY4_LL_TUNING"])
def test_disabled_factory_keeps_native_without_querying_scope(monkeypatch, key):
    owned = policy(monkeypatch)
    monkeypatch.setenv(key, "0")
    monkeypatch.setattr(
        owned,
        "_standard_target_supported",
        lambda *a: pytest.fail("disabled scope queried"),
    )
    monkeypatch.setattr(owned.HcuCTMaskedExperts, "__init__", lambda self, *a: None)
    _, moe, quant, prepare = config()
    assert (
        type(owned.make_ll_experts(moe, quant, object(), object(), prepare))
        is owned.HcuCTMaskedExperts
    )
