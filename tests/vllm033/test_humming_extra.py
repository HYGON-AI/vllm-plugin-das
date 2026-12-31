# SPDX-License-Identifier: Apache-2.0
"""CPU admission, weight lifetime and fallback tests for extra projections."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.dsv41 import humming_extra as extra, humming_projections as proj


def prefill(**kw):
    return NS(**dict(dict(complete_prompts=True, has_cached_prefix=False, transport_only=False), **kw))


@pytest.fixture(autouse=True)
def compressor_defaults(monkeypatch):
    for switch in ("VLLM_HCU_DSV41_COMPRESSOR_PREFILL", "HCU_DISABLE_OPS",
                   "VLLM_HCU_PREFILL_COMPRESSOR_GEMM", "VLLM_HCU_COMPRESSOR_GEMM_MODE"):
        monkeypatch.delenv(switch, raising=False)


def test_default_and_overrides(monkeypatch):
    monkeypatch.delenv(extra._ENV, raising=False)
    assert extra.selected() == {"router", "engram", "single_kv", "compressor"}
    for disabled in ("none", ""):
        monkeypatch.setenv(extra._ENV, disabled)
        assert not extra.selected()
    monkeypatch.setenv(extra._ENV, "router, engram")
    assert extra.selected() == {"router", "engram"}
    monkeypatch.setenv(extra._ENV, "all")
    assert extra.selected() == {"router", "engram", "single_kv", "compressor"}
    monkeypatch.setenv(extra._ENV, "router,unknown")
    with pytest.raises(ValueError, match="unknown"):
        extra.selected()


@pytest.fixture
def dense(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(extra, "_K", 32)
    monkeypatch.setattr(extra, "_N", dict.fromkeys(extra._N, 32))
    w = torch.ones(32, 32, dtype=torch.bfloat16)

    def pack(x):
        x.zero_()
        return x.view(torch.int32).view(1, 1, 2, 64, 4)

    gemm = Mock(side_effect=lambda x, *a, **kw: torch.empty(x.shape, dtype=torch.float32))
    return w, (pack, gemm)


@pytest.mark.parametrize("name,allowed,blocked", [
    ("router", (2817, 2943, 2945, 3071, 3073, 3199, 3201, 3264, 4095, 4096, 4112),
     (0, 2048, 2816, 2944, 3072, 3200, 4113, 8192)),
    ("compressor", (1665, 1792, 1835, 1837, 2048, 2496, 4096, 4112),
     (0, 832, 833, 1024, 1280, 1536, 1664, 1836, 4113, 8192)),
    ("single_kv", (2049, 2496, 3072, 4095, 4096), (0, 1536, 2048, 4097, 8192)),
])
@pytest.mark.parametrize("pages", [
    prefill(), prefill(has_cached_prefix=True),
    prefill(complete_prompts=False),
    prefill(complete_prompts=False, has_cached_prefix=True),
    prefill(complete_prompts=False, transport_only=True),
])
def test_measured_intervals(dense, name, allowed, blocked, pages):
    w, provider = dense
    op = extra._Dense(name, 0, w, provider)
    assert w.min().item() == 1
    x = torch.empty(8192, 32, dtype=torch.bfloat16)
    for m in allowed:
        assert op.project(x[:m], w, pages).dtype == torch.float32
        assert provider[1].call_args.kwargs["schedule_id"] == 22
    for m in blocked:
        assert op.project(x[:m], w, pages) is None
    assert provider[1].call_count == len(allowed)


@pytest.mark.parametrize("cached", [False, True])
def test_changed_or_unsafe_operands(dense, monkeypatch, cached):
    w, provider = dense
    op = extra._Dense("router", 0, w, provider)
    x = torch.empty(4096, 32, dtype=torch.bfloat16)
    pages = prefill(has_cached_prefix=cached)
    assert op.project(x, w, None) is None
    assert not proj.eligible_batch("engram", 4096, None)
    for other in (x.float(), x[:, :16], x.clone().requires_grad_(), x.reshape(32, -1).t()):
        assert op.project(other, w, pages) is None
    assert op.project(x, w.clone(), pages) is None
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert op.project(x, w, pages) is None
    w.add_(1)
    assert op.project(x, w, pages) is None
    provider[1].assert_not_called()


def test_invalid_result_and_kernel_failure_propagate(dense):
    w, (pack, _) = dense
    x = torch.empty(4096, 32, dtype=torch.bfloat16)
    for gemm, msg in ((Mock(return_value=x), "Invalid Humming"),
                      (Mock(side_effect=RuntimeError("failure")), "failure")):
        op = extra._Dense("router", 0, w, (pack, gemm))
        with pytest.raises(RuntimeError, match=msg):
            op.project(x, w, prefill())


@pytest.mark.parametrize("name", ["router", "compressor", "single_kv"])
def test_missing_dense_provider(monkeypatch, name):
    monkeypatch.setattr(extra.backend, "probe", lambda *args: (None, "missing W16A16"))
    counts = {}
    extra.bind_dense(None, None, {name}, "auto", counts)
    assert not counts
    with pytest.raises(RuntimeError, match="missing W16A16"):
        extra.bind_dense(None, None, {name}, "humming", counts)


@pytest.mark.parametrize("key,value", [
    ("VLLM_HCU_DSV41_COMPRESSOR_PREFILL", "1"),
    ("HCU_DISABLE_OPS", "vllm_compressor_gemm"),
    ("VLLM_HCU_PREFILL_COMPRESSOR_GEMM", "0"),
    ("VLLM_HCU_COMPRESSOR_GEMM_MODE", "auto"),
])
@pytest.mark.parametrize("selection", ["auto", "humming"])
def test_compressor_override_prevents_packing(dense, monkeypatch, key, value, selection):
    monkeypatch.setenv(key, value)
    w, (pack, gemm) = dense
    pack = Mock(wraps=pack)
    probe = Mock(return_value=((pack, gemm), None))
    monkeypatch.setattr(extra.backend, "probe", probe)
    owners = {i: NS() for i in (2, 8, 14, 20)}
    monkeypatch.setattr(extra, "_target", lambda model, name, i: (owners[i], w))
    names = {"compressor", "single_kv"}
    counts = {}
    if selection == "humming":
        with pytest.raises(RuntimeError, match=key):
            extra.bind_dense(None, None, names, selection, counts)
    else:
        extra.bind_dense(None, None, names, selection, counts)
    pack.assert_not_called()
    probe.assert_not_called()
    assert not counts
    assert not any(hasattr(owner, "_hcu_humming_compressor") for owner in owners.values())


@pytest.mark.parametrize("pages", [
    prefill(), prefill(has_cached_prefix=True),
    prefill(complete_prompts=False),
    prefill(complete_prompts=False, has_cached_prefix=True),
    prefill(complete_prompts=False, transport_only=True),
])
def test_engram_rows(pages):
    for m in (49, 50, 64, 65, 128, 257, 512, 640, 769, 832, 897, 4032, 4096, 4112):
        assert proj.eligible_batch("engram", m, pages)
    for m in (0, 1, 40, 48, 129, 256, 641, 768, 898, 1024, 2048, 3072, 4031, 4113, 8192):
        assert not proj.eligible_batch("engram", m, pages)


def test_engram_gap_calls_original_before_quantizing():
    op = object.__new__(proj._Projection)
    op.name, op.layer, op.device = "engram", NS(), torch.device("cpu")
    op.pages = prefill
    op.original = Mock(return_value="native")
    op.quant = Mock(side_effect=AssertionError)
    x = torch.empty((1024, 6144), dtype=torch.bfloat16)
    assert op.apply(op.layer, x) == "native"
    op.original.assert_called_once_with(op.layer, x, None)
    op.quant.assert_not_called()


@pytest.mark.parametrize("name", ["wo_b", "down", "gate_up", "indexer"])
def test_cached_projection_ranges_and_fallback(name):
    assert proj.eligible_batch(name, 4096, prefill())
    assert not proj.eligible_batch(name, 4096, None)
    for pages in (prefill(has_cached_prefix=True), prefill(complete_prompts=False),
                  prefill(complete_prompts=False, transport_only=True)):
        for rows in (2047, 2048, 2503, 4095, 4096, 4097):
            assert proj.eligible_batch(name, rows, pages) == (2048 <= rows <= 4096)


@pytest.mark.parametrize("cached", [False, True])
def test_post_load_targets_and_native_fallback(dense, monkeypatch, cached):
    import sys
    from hcu_vllm_das.dsa_prefill_pages import prefill_pages_scope
    from hcu_vllm_das.moe import router_stagger

    w, provider = dense
    monkeypatch.setattr(extra.backend, "probe", lambda *args: (provider, None))
    monkeypatch.setattr(router_stagger, "_eligible", lambda gate: True)
    monkeypatch.setattr(router_stagger, "_eligible_bound", lambda gate: gate.allowed)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.v41_pcp_layer_split", NS(LayerSplitAttentionMixin=NS))

    def layer():
        gate = NS(weight=w, allowed=True, forward=lambda x: "native", _return=lambda y: (y, None))
        comp = NS(fused_wkv_wgate=NS(weight=w))
        return NS(ffn=NS(gate=gate), attn=NS(aux_stream_list=None, compressor=comp))

    model = NS(layers=[layer() for _ in range(40)])
    counts = {}
    monkeypatch.delenv(extra._ENV, raising=False)
    extra.bind_dense(model, None, extra.selected(), "auto", counts)
    assert counts == {"router": 20, "compressor": 3, "single_kv": 1}
    assert [i for i, dec in enumerate(model.layers) if hasattr(dec.attn, "_hcu_humming_compressor")] == [
        2, 8, 14, 20]
    gate = model.layers[0].ffn.gate
    x = torch.empty((4096, 32), dtype=torch.bfloat16)
    assert gate.forward(x) == "native"
    with prefill_pages_scope(prefill(has_cached_prefix=cached)):
        y, bias = gate.forward(x)
        assert y.shape == x.shape and bias is None
        assert model.layers[20].ffn.gate.forward(x) == "native"
        assert gate.forward(x[:2048]) == "native"
        assert gate.forward(x[:3072]) == "native"
        gate.allowed = False
        assert gate.forward(x) == "native"
    provider[1].assert_called_once()


def test_engram_abi(monkeypatch):
    import sys
    sid = NS(W8_DENSE_N128=51, STATIC_BM128_NW4_GN1=11, STATIC_BM128_NW4_GN4=19)
    monkeypatch.setitem(sys.modules, "humming.ops.hip_w8a8", NS(W8A8ScheduleId=sid))
    assert extra.check_engram_abi()
    sid.W8_DENSE_N128 = 52
    with pytest.raises(ImportError):
        extra.check_engram_abi()
