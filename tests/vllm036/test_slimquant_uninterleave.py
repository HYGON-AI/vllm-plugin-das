# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for split gate/up W4A8 activation dispatch."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import slimquant_packed_aiter as packed
from vllm.model_executor.layers.fused_moe.activation import MoEActivation


@pytest.fixture
def moe(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(packed, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(packed.lifecycle, "check_health", lambda: None)
    parallel = NS(dp_size=1, ep_size=1, tp_size=2, use_ep=False, enable_eplb=False,
                  all2all_backend="allgather_reducescatter")
    return NS(moe_parallel_config=parallel, num_local_experts=4, num_experts=4,
              experts_per_token=2, moe_backend="aiter", is_act_and_mul=True,
              activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE, in_dtype=torch.bfloat16,
              swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0)


def _vendor(monkeypatch, provider):
    monkeypatch.setitem(sys.modules, "aiter", NS(QuantType=NS(per_Token=object())))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", NS(fused_moe=provider))
    monkeypatch.setitem(sys.modules, "aiter.fused_moe_layout", NS(fused_moe_prepare_weights=object()))


@pytest.mark.parametrize("family,layout,ep,alpha,limit", [
    ("moe_c", "marlin", True, 1.702, 7.0),
    ("triton", "raw", False, 1.25, 5.5),
])
def test_split_activation_reaches_local_provider(moe, monkeypatch, family, layout, ep, alpha, limit):
    moe.swiglu_alpha, moe.swiglu_limit = alpha, limit
    if ep:
        moe.num_local_experts = 2
        vars(moe.moe_parallel_config).update(use_ep=True, ep_size=2, tp_size=1)
    method = packed.SlimQuantPackedAiterExperts(moe)
    prepared = NS(layout=layout, decision=NS(family=family))

    def provider(x, w1, w2, weights, ids, *, activation, gemm1_alpha, gemm1_limit,
                 quant_type, quant_dtype_a, dtype, prepared):
        # Vendor "swigluoai" would read alternating columns of the packed matrix.
        assert activation == "silu"
        assert (gemm1_alpha, gemm1_limit) == (alpha, limit)
        assert prepared.decision.family == family
        return ids

    _vendor(monkeypatch, provider)
    method.prepare()
    method._prepared = (object(), object(), prepared)
    method._rejected_prefill_rows = set()
    layer = NS(_slimquant_geometry=(moe.num_local_experts, 8, 4), _slimquant_ready=True,
               expert_map=torch.tensor([-1, -1, 0, 1], dtype=torch.int32))
    x = NS(is_cuda=True, dtype=moe.in_dtype, ndim=2, shape=(2, 8), is_contiguous=lambda: True)
    ids = torch.tensor([[2, 3], [3, 2]], dtype=torch.int32)
    monkeypatch.setattr(packed, "prepare_packed_provider_inputs", lambda *args: args)
    result = method.apply(layer, x, torch.ones(2, 2), ids)
    assert torch.equal(result, ids - 2 if ep else ids)


@pytest.mark.parametrize("field,value", [
    ("activation", MoEActivation.SWIGLUOAI), ("activation", MoEActivation.SILU),
    ("swiglu_alpha", None), ("swiglu_alpha", 0), ("swiglu_alpha", float("nan")),
    ("swiglu_alpha", float("inf")), ("swiglu_alpha", True), ("swiglu_limit", None),
    ("swiglu_beta", None), ("swiglu_beta", 0.0), ("swiglu_beta", True),
    ("activation_situ_beta", 1.0), ("is_act_and_mul", False),
])
def test_split_activation_rejects_incompatible_modes(moe, field, value):
    setattr(moe, field, value)
    with pytest.raises(ValueError, match="Packed SlimQuant requires"):
        packed.SlimQuantPackedAiterExperts(moe)


@pytest.mark.parametrize("field,value", [
    ("swiglu_alpha", 1.25), ("swiglu_limit", 4.5), ("swiglu_beta", 0.0),
])
def test_split_activation_checks_layer_before_allocation(moe, field, value):
    method = packed.SlimQuantPackedAiterExperts(moe)
    layer = torch.nn.Module()
    layer.activation = moe.activation
    layer.swiglu_alpha, layer.swiglu_beta, layer.swiglu_limit = 1.702, 1.0, 7.0
    setattr(layer, field, value)
    with pytest.raises(ValueError, match="Packed SlimQuant"):
        method.create_weights(layer, 4, 8, 4, torch.bfloat16)
    assert not list(layer.parameters())


def test_split_activation_requires_explicit_alpha_abi(moe, monkeypatch):
    _vendor(monkeypatch, lambda *args, gemm1_limit=None, **kwargs: None)
    with pytest.raises(RuntimeError, match="gemm1_alpha"):
        packed.SlimQuantPackedAiterExperts(moe).prepare()


@pytest.mark.parametrize("limit", [None, 6.5, 10.0])
def test_step_preserves_post_silu_clamp(moe, monkeypatch, limit):
    moe.activation = MoEActivation.SWIGLUSTEP
    moe.swiglu_alpha = moe.swiglu_beta = None
    moe.swiglu_limit = limit
    method = packed.SlimQuantPackedAiterExperts(moe)
    assert ("asm", "raw") not in method._layouts
    called = []

    def provider(*args, activation, gemm1_limit=None, **kwargs):
        called.append((activation, gemm1_limit))
        return args[0]

    _vendor(monkeypatch, provider)
    method.prepare()
    method._prepared = (object(), object(), NS(layout="raw"))
    method._rejected_prefill_rows = set()
    monkeypatch.setattr(packed, "prepare_packed_provider_inputs", lambda *args: args)
    x = NS(is_cuda=True, dtype=moe.in_dtype, ndim=2, shape=(2, 8), is_contiguous=lambda: True)
    layer = NS(_slimquant_geometry=(4, 8, 4), _slimquant_ready=True)
    method.apply(layer, x, torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int32))
    assert called == [("swiglustep", limit)]
    layer.activation = MoEActivation.SILU
    layer.swiglu_limit = limit
    with pytest.raises(ValueError, match="differs"):
        method.create_weights(layer, 4, 8, 4, torch.bfloat16)


@pytest.mark.parametrize("silu", [False, True])
def test_clamped_activation_rejects_asm_before_binding_weights(moe, monkeypatch, silu):
    if silu:
        moe.activation = MoEActivation.SILU
        moe.swiglu_alpha = moe.swiglu_beta = None
    method = packed.SlimQuantPackedAiterExperts(moe)
    method._quant_type = object()
    prepared = NS(layout="raw", decision=NS(family="asm", layout="raw"))
    method._prepare_weights = lambda *args, **kwargs: (None, None, prepared)
    monkeypatch.setattr(packed, "prepare_legacy_moec", lambda *_: None)
    monkeypatch.setattr(packed.runtime_utils, "is_weights_pre_processed", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 1))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    w13 = torch.zeros(4, 8, 4, dtype=torch.int8)
    layer = NS(_slimquant_ready=False, _slimquant_geometry=(4, 8, 4),
               _slimquant_loaded={"w13_weight": {(e, s) for e in range(4) for s in ("w1", "w3")}},
               w13_weight=w13, w2_weight=torch.zeros(4, 8, 2, dtype=torch.int8),
               w13_weight_scale=torch.ones(4, 8, 1), w2_weight_scale=torch.ones(4, 8, 1))
    with pytest.raises(RuntimeError, match="unsupported packed SlimQuant AITER layout"):
        method.process_weights_after_loading(layer)
    assert layer.w13_weight is w13 and not layer._slimquant_ready
