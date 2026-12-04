# SPDX-License-Identifier: Apache-2.0
"""Qualify the vendor gate on HCU; run with VLLM_PLUGINS=hcu_adapter."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.hcu


@pytest.fixture(scope="module")
def backend():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("HCU required")
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin

    hcu_runtime_plugin()
    from hcu_vllm_das.models.hy_v4_flash import fused_routing as target
    from vllm.model_executor.layers.fused_moe.router import grouped_topk_router as core

    return torch, target, core


@pytest.fixture
def routers(backend, monkeypatch):
    torch, target, core = backend
    from aiter.ops.topk import moe_fused_gate
    import vllm.forward_context as forward_context

    context = SimpleNamespace(is_padding=None)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(core, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(core, "get_forward_context", lambda: context)
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    # Compare the installed Core body without creating separate compile caches.
    reference = getattr(core.grouped_topk, "_torchdynamo_orig_callable", core.grouped_topk)
    monkeypatch.setattr(core, "grouped_topk", reference)
    bias = torch.linspace(-.1, .1, 512, device="cuda")

    def make(scale):
        router = core.GroupedTopKRouter(
            top_k=16, global_num_experts=512, num_expert_group=1, topk_group=1,
            renormalize=True, scoring_func="sigmoid", routed_scaling_factor=scale,
            e_score_correction_bias=bias, skip_padding=True,
        )
        router._hcu_flash_original_routing = core.GroupedTopKRouter._compute_routing
        router._hcu_flash_fused_gate = moe_fused_gate
        return router

    return make, context


def check(torch, actual, expected):
    aw, ai = actual
    ew, ei = expected
    assert bool(torch.isfinite(aw).all() & torch.isfinite(ew).all())
    assert ai.dtype == ei.dtype
    ai, ap = ai.sort(1)
    ei, ep = ei.sort(1)
    torch.testing.assert_close(ai, ei, rtol=0, atol=0)
    torch.testing.assert_close(aw.gather(1, ap.long()), ew.gather(1, ep.long()),
                               rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("rows", [1, 6, 12, 24, 96, 384, 1024, 8192])
@pytest.mark.parametrize("dtype", [None, "int32", "int64"])
@pytest.mark.parametrize("scale", [1.0, 3.998])
def test_vendor_gate_preserves_experts_weights_scale_and_padding(backend, routers, rows, dtype, scale):
    torch, target, _ = backend
    make, context = routers
    router = make(scale)
    torch.manual_seed(20261204 + rows)
    hidden = torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(rows, 512, device="cuda")
    context.is_padding = torch.arange(rows, device="cuda") % 3 == 0
    dtype = getattr(torch, dtype) if dtype else None
    expected = router._compute_routing(hidden, logits, dtype)
    actual = target._compute_routing(router, hidden, logits, dtype)
    check(torch, actual, expected)


@pytest.mark.parametrize("rows", [6, 24])
def test_changed_input_and_nan_padding_graph_replay(backend, routers, rows):
    torch, target, _ = backend
    make, context = routers
    router = make(3.998)
    hidden = torch.ones(rows, 1536, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(rows, 512, device="cuda")
    context.is_padding = torch.zeros(rows, device="cuda", dtype=torch.bool)
    target._compute_routing(router, hidden, logits, torch.int32)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = target._compute_routing(router, hidden, logits, torch.int32)
    logits.normal_()
    graph.replay()
    check(torch, actual, router._compute_routing(hidden, logits, torch.int32))
    context.is_padding.fill_(True)
    logits.fill_(float("nan"))
    graph.replay()
    assert bool((actual[0] == 0).all() & (actual[1] == -1).all())
    context.is_padding.fill_(False)
    logits.normal_()
    graph.replay()
    check(torch, actual, router._compute_routing(hidden, logits, torch.int32))


def test_fallback_keeps_original_routing_call(backend, routers):
    torch, target, _ = backend
    make, _ = routers
    router = make(1.0)
    hidden = torch.empty(1, 1536, device="cuda", dtype=torch.float16)
    logits = torch.empty(1, 512, device="cuda")
    token_ids = object()
    calls = []
    sentinel = object()

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    router._hcu_flash_original_routing = original
    assert target._compute_routing(router, hidden, logits, torch.int32,
                                   input_ids=token_ids) is sentinel
    assert calls == [((router, hidden, logits, torch.int32), {"input_ids": token_ids})]


def test_instance_binding_preserves_core_router_type_and_is_idempotent(backend, routers, monkeypatch):
    torch, target, core = backend
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Config
    import vllm.config as config

    make, _ = routers
    router = make(3.998)
    del router._hcu_flash_original_routing
    del router._hcu_flash_fused_gate
    parallel = SimpleNamespace(
        tensor_parallel_size=4, pipeline_parallel_size=1, data_parallel_size=1,
        prefill_context_parallel_size=1, decode_context_parallel_size=1,
        enable_expert_parallel=False, enable_eplb=False, enable_elastic_ep=False,
    )
    cfg = SimpleNamespace(parallel_config=parallel, offload_config=SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)))
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    quant = object.__new__(HYV4FlashAiterW4A8Config)
    method_type = router.routing_method_type
    target.bind_native_fused_router(router, quant)
    assert type(router) is core.GroupedTopKRouter
    assert router.routing_method_type == method_type
    assert router._compute_routing.__func__ is target._compute_routing
    target.bind_native_fused_router(router, quant)
    parallel.tensor_parallel_size = 2
    other = make(1.0)
    del other._hcu_flash_original_routing
    del other._hcu_flash_fused_gate
    target.bind_native_fused_router(other, quant)
    assert other._compute_routing.__func__ is core.GroupedTopKRouter._compute_routing
