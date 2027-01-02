# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for packed CT selection and plan validation, without HCU claims."""
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def case(monkeypatch):
    import torch
    from hcu_vllm_das.quantization import channel_w4a8 as owner, ct_aiter_tp as tp

    scheme = dict(
        format="pack-quantized",
        weights=NS(type="int", strategy="channel", num_bits=4),
        input_activations=NS(type="int", strategy="token", num_bits=8, dynamic=True),
    )
    parallel = NS(tp_rank=1, tp_size=8, use_ep=False, ep_size=1, dp_size=1, pcp_size=1,
                  enable_eplb=False)
    moe = NS(moe_backend="aiter", moe_parallel_config=parallel, in_dtype=torch.bfloat16,
             tp_size=8, ep_size=1, dp_size=1, pcp_size=1, is_sequence_parallel=False,
             hidden_dim=6144, hidden_dim_unpadded=6144, intermediate_size_per_partition=256,
             intermediate_size_per_partition_unpadded=256, num_logical_experts=256,
             num_local_experts=256, num_experts=256, experts_per_token=8,
             max_num_tokens=64, activation=NS(value="silu"), is_act_and_mul=True,
             is_lora_enabled=False, has_bias=False, swiglu_alpha=None, swiglu_beta=None)
    config = NS(load_config=NS(load_format="auto"), offload_config=None,
                compilation_config=NS(cudagraph_mode=tp.CUDAGraphMode.FULL_AND_PIECEWISE,
                                      cudagraph_capture_sizes=[1, 4, 16, 64, 128]))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(tp, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(tp, "_device_architecture", lambda: "gfx936")
    return NS(tp=tp, owner=owner, moe=moe, scheme=scheme, config=config, parallel=parallel)


@pytest.mark.parametrize("arch, fmt", [
    ("gfx936", "auto"), ("gfx938", "safetensors"), ("gfx92a", "auto"), ("gfx946", "auto")
])
def test_explicit_aiter_keeps_tp_packed(case, monkeypatch, arch, fmt):
    monkeypatch.setattr(case.tp, "_device_architecture", lambda: arch)
    case.config.load_config.load_format = fmt
    method = case.owner.channel_moe_method(case.scheme, case.moe, "model.mlp.experts")
    assert type(method) is case.tp.CTTPAiterW4A8Method
    assert method.moe is case.moe


@pytest.mark.parametrize("reason", [
    "auto", "triton", "ep", "disabled", "arch", "offload", "prefetch", "ipc_cache",
    "padded", "incomplete", "fp16", "pcp", "rank", "static", "actorder",
])
def test_ineligible_uses_existing_method(case, monkeypatch, reason):
    import torch

    if reason in ("auto", "triton"):
        case.moe.moe_backend = reason
    elif reason == "ep":
        case.parallel.use_ep = True
    elif reason == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif reason == "arch":
        monkeypatch.setattr(case.tp, "_device_architecture", lambda: "gfx928")
    elif reason in ("offload", "prefetch"):
        case.config.offload_config = NS(uva=NS(cpu_offload_gb=int(reason == "offload")),
                                        prefetch=NS(offload_group_size=int(reason == "prefetch")))
    elif reason == "ipc_cache":
        case.config.load_config.load_format = "ipc_cache"
    elif reason == "padded":
        case.moe.hidden_dim_unpadded -= 1
    elif reason == "incomplete":
        case.moe.num_local_experts -= 1
    elif reason == "fp16":
        case.moe.in_dtype = torch.float16
    elif reason == "pcp":
        case.parallel.pcp_size = 2
    elif reason == "rank":
        case.parallel.tp_rank = case.parallel.tp_size
    elif reason == "static":
        case.scheme["input_activations"].dynamic = False
    elif reason == "actorder":
        case.scheme["weights"].actorder = "group"

    assert not case.tp.supports_packed_tp(case.scheme, case.moe)
    # Stop at the existing INT8 oracle, which needs the actual runtime.
    monkeypatch.setattr(case.owner, "ChannelW4A8Method", lambda *args: args)
    assert case.owner.channel_moe_method(case.scheme, case.moe, "experts") == (
        case.scheme["weights"], case.scheme["input_activations"], case.moe, "experts")


@pytest.mark.parametrize("hidden, width, supported", [
    (1536, 384, True), (2048, 256, True), (2560, 128, True),
    (4096, 512, True), (6144, 256, True), (2560, 160, False),
])
def test_tp_geometry_defers_tuning_to_provider(case, hidden, width, supported):
    case.moe.hidden_dim = case.moe.hidden_dim_unpadded = hidden
    case.moe.intermediate_size_per_partition = width
    case.moe.intermediate_size_per_partition_unpadded = width
    assert case.tp.supports_packed_tp(case.scheme, case.moe) is supported


@pytest.mark.parametrize("prefix", [
    "model.layers.12.mlp.experts", "language_model.model.layers.0.moe.experts",
    "mtp.layers.1.mlp.experts",
])
def test_format_inheritance_is_not_model_bound(case, prefix):
    group = dict(targets=[prefix], weights=dict(type="int", strategy="channel", num_bits=4),
                 input_activations=dict(type="int", strategy="token", num_bits=8, dynamic=True))
    explicit = dict(group, targets=["dense"], format="int-quantized",
                    weights=dict(type="int", strategy="channel", num_bits=8))
    raw = dict(quant_method="compressed-tensors", format="pack-quantized",
               config_groups={"experts": group, "other": explicit}, ignore=[])
    schemes = case.owner.ChannelW4A8Config.from_config(raw).target_scheme_map
    assert schemes["dense"]["format"] == "int-quantized"
    assert "format" not in group
    method = case.owner.channel_moe_method(schemes[prefix], case.moe, prefix)
    assert type(method) is case.tp.CTTPAiterW4A8Method


def _plan_method(case, change):
    import torch
    calls = []

    def query(tokens, *args, **kwargs):
        assert args == (256, 512, 6144, 6144, 8, 0, torch.bfloat16, "w4a8")
        assert kwargs == dict(activation=case.moe.activation.value, gated=True)
        calls.append(tokens)
        plan = NS(quant_type="w4a8", solution_type="moe_c", dtype=torch.bfloat16,
                  need_shuffle=True, need_shuffle_scale=False, config={"MODE": 1, "BLOCK_SIZE_M": 32})
        if tokens == 16:
            if change == "missing":
                return False, None
            if change == "shuffle":
                plan.need_shuffle = False
            elif change == "scale":
                plan.need_shuffle_scale = True
            elif change == "solution":
                plan.solution_type = "asm"
            elif change == "layout_change":
                plan.solution_type, plan.need_shuffle = "triton", False
            elif change == "padded":
                plan.config["PADDED_K"] = 8192
            elif change == "mode":
                plan.config["MODE"] = True
            elif change == "negative":
                plan.config["MODE"] = -1
            elif change == "layout":
                plan.config["NEW_PACKING"] = True
            elif change == "block":
                plan.config["BLOCK_SIZE_M"] = 0
        return True, plan

    method = case.tp.CTTPAiterW4A8Method(case.moe)
    method._api = NS(config=query, w4a8="w4a8", moe_c="moe_c")
    method.hidden, method.intermediate, method._experts = 6144, 256, 256
    assert method._admit_graph(case.config)
    return method, calls


def test_capture_grid_reuses_only_validated_plans(case, monkeypatch):
    method, calls = _plan_method(case, None)
    case.config.compilation_config.cudagraph_capture_sizes.clear()
    method._validate_capture_plans()
    assert calls == [1, 4, 16, 64]
    method._config_for_tokens(16)
    assert calls == [1, 4, 16, 64]
    monkeypatch.setattr(case.tp.torch.cuda, "current_device", lambda: 2)
    method._check_graph_worker(NS(index=2))
    with pytest.raises(RuntimeError, match="local worker"):
        method._check_graph_worker(NS(index=1))
    case.config.compilation_config.cudagraph_mode = case.tp.CUDAGraphMode.NONE
    assert not method._admit_graph(case.config)


@pytest.mark.parametrize("change", [
    "missing", "shuffle", "scale", "solution", "padded", "mode", "negative", "block", "layout",
    "layout_change"
])
def test_intermediate_capture_plan_must_be_compatible(case, change):
    method, calls = _plan_method(case, change)
    with pytest.raises(RuntimeError, match="M=16") as exc:
        method._validate_capture_plans()
    # The shared parent catches _MissingShape to run its own Triton fallback.
    # Explicit TP must propagate the failure instead of entering that branch.
    assert not isinstance(exc.value, case.tp._MissingShape)
    assert calls == [1, 4, 16]


def test_checkpoint_scales_preserve_fp32_and_missing_shards_fail(case, monkeypatch):
    import torch
    from hcu_vllm_das.models.hy_v4_flash import w4a8

    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: case.config)
    monkeypatch.setattr(w4a8, "get_current_vllm_config", lambda: case.config)
    case.moe.num_experts = case.moe.num_local_experts = case.moe.num_logical_experts = 1
    case.moe.experts_per_token = 1
    method = case.tp.CTTPAiterW4A8Method(case.moe)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = True
    with pytest.raises(ValueError, match="router weights on the input"):
        method.create_weights(layer, 1, 6144, 256, torch.bfloat16)
    layer.apply_router_weight_on_input = False

    def load(param, value, name, shard, expert, return_success):
        assert return_success and shard == "w2"
        param[expert].copy_(value)
        return True

    method.create_weights(layer, 1, 6144, 256, torch.bfloat16, weight_loader=load)
    assert layer.w13_weight_scale.dtype == layer.w2_weight_scale.dtype == torch.float32
    scale = layer.w2_weight_scale
    for dtype in (torch.bfloat16, torch.float32):
        source = torch.full((6144, 1), 1.0001, dtype=dtype)
        scale.weight_loader(scale, source, "w2_weight_scale", "w2", 0)
        assert torch.equal(scale[0], source.float())
    with pytest.raises(ValueError, match="w2_weight_scale"):
        scale.weight_loader(scale, source.half(), "w2_weight_scale", "w2", 0)
    shape = layer.w2_weight_shape
    for dtype in (torch.int32, torch.int64):
        shape.weight_loader(shape, torch.tensor([6144, 2048], dtype=dtype), "w2_weight_shape", "w2", 0)
    with pytest.raises(ValueError, match="incomplete expert checkpoint"):
        method.process_weights_after_loading(layer)


@pytest.mark.parametrize("ep", [1, 2, 4, 8])
def test_packed_config_resolves_local_experts_before_transport(case, monkeypatch, ep):
    from hcu_vllm_das.quantization import ct_w4a8

    p, moe = case.parallel, case.moe
    if ep > 1:
        p.use_ep, p.ep_size, p.ep_rank, p.tp_size, p.tp_rank = True, ep, 1, 1, 0
        moe.tp_size, moe.ep_size = 1, ep
        moe.num_local_experts = moe.num_logical_experts // ep
    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config", lambda: case.config)
    monkeypatch.setattr(ct_w4a8, "validate_topology",
                        lambda *_: pytest.fail("local experts entered DP transport"))
    method = ct_w4a8.make_packed_method(case.scheme, moe)
    assert type(method) is case.tp.CTTPAiterW4A8Method
    assert method.moe is moe


@pytest.mark.parametrize("reason", ["dp", "pcp", "disabled", "auto", "deep_gemm"])
def test_packed_config_preserves_transport_checks(case, monkeypatch, reason):
    from hcu_vllm_das.quantization import ct_w4a8

    if reason in ("dp", "pcp"):
        setattr(case.parallel, reason + "_size", 2)
    elif reason == "disabled":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    else:
        case.moe.moe_backend = reason
    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config", lambda: case.config)

    def validate(config, moe):
        assert config is case.config and moe is case.moe
        raise ValueError("transport checked")

    monkeypatch.setattr(ct_w4a8, "validate_topology", validate)
    with pytest.raises(ValueError, match="transport checked"):
        ct_w4a8.make_packed_method(case.scheme, case.moe)


@pytest.mark.parametrize("ep", [2, 4, 8])
@pytest.mark.parametrize("activation,limit", [("silu", None), ("swiglustep", None), ("swiglustep", 10.0)])
def test_tp_ep_uses_full_width_local_experts(case, ep, activation, limit):
    p, moe = case.parallel, case.moe
    p.use_ep, p.ep_size, p.ep_rank, p.tp_size, p.tp_rank = True, ep, 1, 1, 0
    moe.tp_size, moe.ep_size = 1, ep
    moe.num_local_experts = moe.num_logical_experts // ep
    moe.activation.value = activation
    moe.swiglu_limit = limit
    method = case.owner.channel_moe_method(case.scheme, moe, "model.mlp.experts")
    assert type(method) is case.tp.CTTPAiterW4A8Method
    assert method._partitions == 1
    method._validate_ep(NS(expert_placement_strategy="linear"), moe.num_local_experts,
                        moe.hidden_dim, moe.intermediate_size_per_partition)
    with pytest.raises(ValueError, match="linear"):
        method._validate_ep(NS(expert_placement_strategy="round_robin"),
                            moe.num_local_experts, moe.hidden_dim,
                            moe.intermediate_size_per_partition)
    p.dp_size = 2
    assert not case.tp.supports_packed_tp(case.scheme, moe)
    p.dp_size = 1
    moe.num_local_experts -= 1
    assert not case.tp.supports_packed_tp(case.scheme, moe)


@pytest.mark.parametrize("limit", [None, 10.0])
def test_step_activation_preserved_in_plan_and_execution(case, monkeypatch, limit):
    import torch

    case.moe.activation.value = "swiglustep"
    case.moe.swiglu_limit = limit
    assert case.tp.supports_packed_tp(case.scheme, case.moe)
    method, calls = _plan_method(case, None)
    method._validate_capture_plans()
    assert calls == [1, 4, 16, 64]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(method, "_supports_device", lambda x: True)
    from hcu_vllm_das.models.hy_v4_flash import aiter_w4a8_moe

    monkeypatch.setattr(aiter_w4a8_moe, "_identity", lambda layer: ())
    method._lifecycle, method._weights_processed = (), True
    method._prepared = NS(layout="marlin")
    method._native_weights = (object(), object())
    method._limit, method._prefill, method._batched_tiles = limit, None, None
    method._use_packed_routes, method._rejected_prefill_modes = False, set()
    layer = NS(w13_weight_packed=NS(shape=(256,)), swiglu_limit=limit,
               w13_weight_scale=None, w2_weight_scale=None)
    seen = []

    def execute(x, *args, **kwargs):
        seen.append((kwargs["activation"], kwargs["gemm1_limit"]))
        return x

    method._api.execute = execute
    x = torch.ones((1, 6144), dtype=torch.bfloat16)
    method.apply(layer, x, torch.ones(1, 8), torch.arange(8)[None], None, None)
    assert seen == [("swiglustep", limit)]


def test_moe_c_requery_only_rejected_prefill_modes(monkeypatch):
    import torch
    from hcu_vllm_das.moe.aiter_w4a8 import execute_w4a8

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rejected, calls = set(), []
    w1, w2, mapping = object(), object(), object()

    def plan(m):
        return NS(solution_type="moe_c", config={"MODE": 3 if m > 5 else 2 if m > 2 else 1})

    def run(x, gate, down, scores, ids, **kwargs):
        assert gate is w1 and down is w2 and kwargs["expert_map"] is mapping
        mode = kwargs["moe_config"].config["MODE"]
        calls.append(mode)
        if mode != 1:
            raise RuntimeError(f"unsupported w4a8 GEMM1 prefill kernel mode: {mode}")
        return x + scores * ids

    x = torch.arange(11).view(-1, 1)
    for _ in range(2):
        actual = execute_w4a8(run, plan, rejected, x, w1, w2, x + 1, x + 2,
                              expert_map=mapping, use_weight_shuffle=True)
        assert torch.equal(actual, x + (x + 1) * (x + 2))
    assert calls.count(3) == calls.count(2) == 1
    assert rejected == {2, 3}


@pytest.mark.parametrize("msg,rows,capturing", [
    ("out of memory", 8, False),
    ("unsupported w4a8 GEMM1 prefill kernel mode: 9", 8, False),
    ("unsupported w4a8 GEMM1 prefill kernel mode: 7", 1, False),
    ("unsupported w4a8 GEMM1 prefill kernel mode: 7", 8, True),
])
def test_no_retry_after_other_errors_or_during_capture(monkeypatch, msg, rows, capturing):
    import torch
    from hcu_vllm_das.moe.aiter_w4a8 import execute_w4a8

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError(msg)

    def plan(m):
        return NS(solution_type="moe_c", config={"MODE": 7})

    x = torch.zeros(rows, 1)
    with pytest.raises(RuntimeError, match=msg):
        execute_w4a8(fail, plan, set(), x, None, None, x, x, use_weight_shuffle=True)
    assert calls == [1]


_PREFILL_REJECTION = "unsupported w4a8 GEMM1 prefill kernel mode: 11416401"


def test_prepared_w4a8_reuses_rejected_rows_during_capture(monkeypatch):
    import torch
    from hcu_vllm_das.moe.aiter_w4a8 import execute_prepared_w4a8

    prepared = NS(layout="marlin", decision=NS(family="moe_c"))
    w1, w2 = object(), object()
    x = torch.arange(18, dtype=torch.float32).reshape(9, 2)
    weights = x + 1
    ids = torch.arange(18, dtype=torch.int32).reshape(9, 2) + 2
    calls, rejected = [], set()
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    def run(values, gate, down, scores, routes, **kwargs):
        assert gate is w1 and down is w2 and kwargs["prepared"] is prepared
        assert kwargs["activation"] == "silu"
        start, rows = int(values[0, 0]) // 2, values.shape[0]
        calls.append((start, rows))
        assert torch.equal(values, x[start:start + rows])
        assert torch.equal(scores, weights[start:start + rows])
        assert torch.equal(routes, ids[start:start + rows])
        if rows == 9:
            raise RuntimeError(_PREFILL_REJECTION)
        return values + scores * routes

    slices = [(0, 4), (4, 4), (8, 1)]
    for capturing, cache in ((False, rejected), (True, rejected), (False, set())):
        calls.clear()
        actual = execute_prepared_w4a8(run, cache, x, w1, w2, weights, ids,
                                       prepared=prepared, activation="silu")
        assert torch.equal(actual, x + weights * ids)
        assert calls == (slices if capturing else [(0, 9), *slices])
        assert cache == {9}


@pytest.mark.parametrize("layout,family,rows,capturing,message", [
    ("marlin", "moe_c", 9, True, _PREFILL_REJECTION),
    ("raw", "moe_c", 9, False, _PREFILL_REJECTION),
    ("marlin", "triton", 9, False, _PREFILL_REJECTION),
    ("marlin", "moe_c", 1, False, _PREFILL_REJECTION),
    ("marlin", "moe_c", 9, False, _PREFILL_REJECTION + " extra"),
    ("marlin", "moe_c", 9, False, _PREFILL_REJECTION.replace("11416401", "unknown")),
    ("marlin", "moe_c", 9, False, _PREFILL_REJECTION.replace("GEMM1", "GEMM2")),
])
def test_prepared_w4a8_propagates_unqualified_failures(
    monkeypatch, layout, family, rows, capturing, message,
):
    import torch
    from hcu_vllm_das.moe.aiter_w4a8 import execute_prepared_w4a8

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    prepared = NS(layout=layout, decision=NS(family=family))
    error = RuntimeError(message)
    calls, rejected = [], set()

    def fail(values, *args, **kwargs):
        calls.append(values.shape[0])
        raise error

    x = torch.zeros(rows, 1)
    with pytest.raises(RuntimeError) as caught:
        execute_prepared_w4a8(fail, rejected, x, None, None, x, x, prepared=prepared)
    assert caught.value is error
    assert calls == [rows]
    assert not rejected
