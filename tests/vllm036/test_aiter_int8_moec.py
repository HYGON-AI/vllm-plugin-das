# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for one-time CT W8A8 TP layout selection."""
import sys
from types import MappingProxyType, SimpleNamespace as NS

import pytest

from hcu_vllm_das.moe import int8_moec as candidate

GEOMETRY = (256, 512, 6144, 6144, 8)


def _plan(default_dtype, **changes):
    values = dict(quant_type="w8a8", solution_type="moe_c", dtype=default_dtype,
                  need_shuffle=True, need_shuffle_scale=False,
                  config={"MODE": 10001102, "BLOCK_SIZE_M": 16})
    return NS(**dict(values, **changes))


@pytest.mark.parametrize("change", [
    {"solution_type": "asm"}, {"quant_type": "w4a8"}, {"dtype": "fp16"},
    {"need_shuffle": False}, {"need_shuffle_scale": True}, {"config": {}},
    {"config": {"MODE": True, "BLOCK_SIZE_M": 16}},
    {"config": {"MODE": 0, "BLOCK_SIZE_M": 16}},
    {"config": {"MODE": 1, "BLOCK_SIZE_M": 0}},
    {"config": {"MODE": 1, "BLOCK_SIZE_M": 16, "PADDED_K": 8192}},
    {"config": {"MODE": 1, "BLOCK_SIZE_M": 16, "PADDED_K": 0}},
    {"config": {"MODE": 1, "BLOCK_SIZE_M": 16, "PACKING_VERSION": 2}},
    {"need_shuffle_scale": None},
])
def test_incompatible_plan_rejected(change):
    with pytest.raises(candidate._NoPlan, match="M=16"):
        candidate._resolve(True, _plan("bf16", **change),
                           16, GEOMETRY, "bf16", "w8a8", "moe_c")


def test_vendor_miss_and_changed_mode():
    def query(m, *args, **kwargs):
        assert args == (*GEOMETRY, 0, "bf16", "w8a8")
        assert kwargs == dict(activation="silu", use_shuffle=0)
        if m == 3:
            return False, None
        mode, block = (10001103, 16) if m == 1 else (10204101, 64)
        return True, _plan("bf16", config=MappingProxyType(
            {"MODE": mode, "BLOCK_SIZE_M": block, "PADDED_K": None}))

    layout = candidate._select(1, 0, query, (1, 8192), GEOMETRY, "bf16", "w8a8", "moe_c")
    for m, expected in ((1, 10001103), (8192, 10204101)):
        plan = layout.plan(m)
        assert plan.config["MODE"] == expected
    with pytest.raises(candidate._NoPlan, match="M=3"):
        layout.plan(3)


@pytest.mark.parametrize("solution", ["asm", "triton"])
def test_mixed_grid_stays_raw_and_reuses_vendor_plan(solution):
    queried = []
    raw = _plan("bf16", solution_type=solution, need_shuffle=False)

    def query(m, *args, **kwargs):
        assert kwargs == dict(activation="silu", use_shuffle=0)
        queried.append(m)
        return True, raw if m == 16 else _plan("bf16")

    layout = candidate._select(1, 0, query, (1, 16, 128), GEOMETRY, "bf16", "w8a8", "moe_c")
    assert layout.solution is None
    found, selected = layout.raw(16)
    assert found and selected is not raw
    assert all(getattr(selected, key) == value for key, value in vars(raw).items())
    assert layout.raw(16)[1] is selected
    assert layout.raw(1) == (False, None)
    assert queried == [1, 16]


@pytest.fixture
def resident(monkeypatch):
    import torch
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as ct,
    )

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    config = NS(load_config=NS(load_format="auto"), offload_config=None,
                compilation_config=NS(cudagraph_capture_sizes=[1, 4, 16]))
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    moe = NS(moe_backend="aiter", in_dtype=torch.bfloat16, swiglu_limit=None,
             moe_parallel_config=NS(use_ep=False, ep_size=1, tp_size=8),
             num_experts=2, intermediate_size_per_partition=4, hidden_dim=8,
             experts_per_token=2, max_num_tokens=32)
    layer = NS(quant_method=object.__new__(ct.CompressedTensorsW8A8Int8MoEMethod),
               w13_weight=torch.arange(128, dtype=torch.int8).view(2, 8, 8),
               w2_weight=torch.arange(64, dtype=torch.int8).view(2, 8, 4))
    calls = []
    missing = set()

    def query(m, *args, **kwargs):
        assert kwargs == dict(activation="silu", use_shuffle=0)
        calls.append(("auto", m))
        if m in missing:
            return False, None
        return True, _plan(torch.bfloat16)

    def shuffle(a, b, plan, block_shape):
        assert plan.quant_type == "w8a8" and block_shape is None
        calls.append("shuffle")
        return a.flip(2), b.flip(2)

    vendor = NS(MoeSolutionType=NS(MOE_C="moe_c"), MoeQuantType=NS(W8A8="w8a8"),
                get_aiter_moe_config=query, aiter_moe_shfl_weight=shuffle,
                aiter_moe=lambda *args, **kwargs: (args, kwargs))
    monkeypatch.setitem(sys.modules, "aiter", NS(moe=vendor))
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)
    return NS(config=config, layer=layer, moe=moe, calls=calls, missing=missing, vendor=vendor)


@pytest.mark.parametrize("policy", ["auto", "ep", "disabled", "clamp", "offload", "ipc", "custom"])
def test_existing_layout_owners_are_untouched(resident, monkeypatch, policy):
    c = resident
    if policy == "auto":
        c.moe.moe_backend = "auto"
    elif policy == "ep":
        c.moe.moe_parallel_config.use_ep = True
    elif policy == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif policy == "clamp":
        c.moe.swiglu_limit = 10
    elif policy == "offload":
        c.config.offload_config = NS(uva=NS(cpu_offload_gb=1))
    elif policy == "ipc":
        c.config.load_config.load_format = "ipc_cache"
    elif policy == "custom":
        c.layer.quant_method = object()
    assert candidate.prepare(c.moe, c.layer) is None
    assert not c.calls


def test_qualified_asm_geometry_still_uses_automatic_layout(resident):
    # Existing fallback evidence must not preempt an installed local plan.
    c = resident
    c.moe.moe_parallel_config.tp_size = 1
    c.moe.num_experts, c.moe.intermediate_size_per_partition = 128, 768
    c.moe.hidden_dim, c.moe.experts_per_token = 2048, 8
    route = candidate.prepare(c.moe, c.layer)
    assert route.solution == "moe_c"
    assert c.calls == [("auto", m) for m in (1, 32, 4, 16)] + ["shuffle"]


@pytest.mark.parametrize("capture", [[], [1, 4, 16]])
@pytest.mark.parametrize("outcome", ["missing", "raw", "hit", "launch_error"])
def test_unsampled_tp1_prefill_keeps_packed_weights(resident, capture, outcome):
    import torch

    c = resident
    c.moe.moe_parallel_config.tp_size = 1
    c.moe.num_experts, c.moe.intermediate_size_per_partition = 128, 768
    c.moe.hidden_dim, c.moe.experts_per_token = 2048, 8
    c.config.compilation_config.cudagraph_capture_sizes = capture
    original = c.vendor.get_aiter_moe_config
    launches = []
    queries = []

    def query(m, *args, **kw):
        queries.append(m)
        if m == 17 and outcome == "missing":
            return False, None
        if m == 17 and outcome == "raw":
            return True, _plan(torch.bfloat16, solution_type="triton", need_shuffle=False)
        found, plan = original(m, *args, **kw)
        plan.config["MODE"] = 10000000 + m
        return found, plan

    c.vendor.get_aiter_moe_config = query
    w1, w2 = c.layer.w13_weight, c.layer.w2_weight
    before = w1.clone(), w2.clone()
    route = candidate.prepare(c.moe, c.layer)
    assert route.solution == "moe_c"
    assert torch.equal(w1, before[0].flip(2)) and torch.equal(w2, before[1].flip(2))
    scales = NS(w1_scale=object(), w2_scale=object())
    x = torch.arange(17 * 8, dtype=torch.bfloat16).view(17, 8)
    ids = torch.arange(34, dtype=torch.int64).view(17, 2)
    weights = ids.float() / 34

    def launch(hidden, a, b, scores, indices, **kw):
        start = sum(launches)
        end = start + len(hidden)
        launches.append(len(hidden))
        assert a is w1 and b is w2 and kw["use_weight_shuffle"]
        assert kw["moe_config"] is route.packed_plan
        assert kw["moe_config"].config["MODE"] == 10000001
        assert kw["w1_scale"] is scales.w1_scale and kw["w2_scale"] is scales.w2_scale
        assert torch.equal(indices, ids[start:end].int())
        assert torch.equal(scores, weights[start:end])
        if outcome == "launch_error":
            raise RuntimeError("native failure")
        return hidden * 2

    c.vendor.aiter_moe = launch
    if outcome == "launch_error":
        with pytest.raises(RuntimeError, match="native failure"):
            route.apply(x, w1, w2, weights, ids, scales)
    else:
        assert torch.equal(route.apply(x, w1, w2, weights, ids, scales), x * 2)
    assert launches == [17]
    assert 17 not in queries


def test_capture_miss_does_not_shuffle(resident):
    c = resident
    c.missing.add(4)
    route = candidate.prepare(c.moe, c.layer)
    assert route.solution is None and route.raw(4) == (False, None)
    assert c.calls.count(("auto", 4)) == 1 and "shuffle" not in c.calls


@pytest.mark.parametrize("fp16", [False, True])
def test_raw_triton_selected_by_vendor_executes_once_without_requery(resident, fp16):
    import torch
    from hcu_vllm_das.moe.fused_moe_aiter import apply_aiter_int8_moe

    c = resident
    if fp16:
        c.moe.in_dtype = torch.float16
    dtype = c.moe.in_dtype
    calls = []
    plan = _plan(dtype, solution_type="triton", need_shuffle=False, config={"BLOCK_SIZE_M": 16})

    def query(m, *args, **kwargs):
        assert kwargs == dict(activation="silu", use_shuffle=0)
        calls.append(m)
        return True, plan

    c.vendor.get_aiter_moe_config = query
    route = candidate.prepare(c.moe, c.layer)
    assert route.solution is None and not c.calls
    _, kw = apply_aiter_int8_moe(
        hidden_states=torch.zeros(1, 8, dtype=dtype), w1=c.layer.w13_weight,
        w2=c.layer.w2_weight, topk_ids=torch.tensor([[0, 1]], dtype=torch.int32),
        topk_weights=torch.ones(1, 2), moe_config=c.moe, expert_map=None,
        quant_config=NS(use_int8_w8a8=True), activation="silu", output_dtype=dtype,
        tp_layout=route,
    )
    assert calls == [1]
    assert kw["moe_config"] is not plan and kw["use_weight_shuffle"] is False
    assert all(getattr(kw["moe_config"], key) == value for key, value in vars(plan).items())


def test_prepare_preserves_storage_scales_and_never_uses_raw_fallback(resident):
    import torch
    c = resident
    owners = c.layer.w13_weight, c.layer.w2_weight
    before = [(w.data_ptr(), w.clone()) for w in owners]
    route = candidate.prepare(c.moe, c.layer)
    assert route is not None
    for tensor, (ptr, original) in zip(owners, before):
        assert tensor.data_ptr() == ptr and torch.equal(tensor, original.flip(2))
    scales = NS(w1_scale=object(), w2_scale=object())
    ids = torch.tensor([[0, 1], [1, 0], [-1, 0], [1, -1]], dtype=torch.int32)
    args, kwargs = route.apply(torch.zeros(4, 8), *owners, torch.ones(4, 2), ids, scales)
    assert args[1] is owners[0] and args[2] is owners[1]
    assert args[4] is ids
    assert kwargs["w1_scale"] is scales.w1_scale and kwargs["w2_scale"] is scales.w2_scale
    assert kwargs["use_weight_shuffle"] is True
    assert c.calls.count("shuffle") == c.calls.count(("auto", 4)) == 1
    assert kwargs["moe_config"] is route.packed_plan
    c.missing.add(17)
    with pytest.raises(RuntimeError, match="M=17"):
        route.plan(17)


def test_moe_c_checks_int64_routes_before_narrowing(resident):
    import torch

    c = resident
    route = candidate.prepare(c.moe, c.layer)
    ids = torch.tensor([[0, 1], [-1, 2], [2**40, -(2**40) + 1], [1, 0]], dtype=torch.int64)
    before = ids.clone()
    weights = torch.ones(4, 2)
    args, _ = route.apply(torch.zeros(4, 8), c.layer.w13_weight, c.layer.w2_weight,
                          weights, ids, NS(w1_scale=None, w2_scale=None))
    native = args[4]
    assert native.dtype == torch.int32 and native.is_contiguous()
    assert native.device == ids.device and args[3] is weights
    assert native.tolist() == [[0, 1], [-1, -1], [-1, -1], [1, 0]]
    assert torch.equal(ids, before)


def test_moe_c_rejects_non_integer_routes(resident):
    import torch

    c = resident
    route = candidate.prepare(c.moe, c.layer)
    with pytest.raises(ValueError, match="expert IDs"):
        route.apply(torch.zeros(4, 8), c.layer.w13_weight, c.layer.w2_weight,
                    torch.ones(4, 2), torch.zeros(4, 2), NS(w1_scale=None, w2_scale=None))


def test_changed_shuffle_shape_is_rejected_before_copy(resident):
    import torch
    c = resident
    original = c.layer.w13_weight.clone()
    c.vendor.aiter_moe_shfl_weight = lambda a, b, *args, **kw: (a.flip(2), b.flatten())
    with pytest.raises(RuntimeError, match="weight contract"):
        candidate.prepare(c.moe, c.layer)
    assert torch.equal(c.layer.w13_weight, original)
