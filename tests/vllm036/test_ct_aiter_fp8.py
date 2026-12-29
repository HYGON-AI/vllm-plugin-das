# SPDX-License-Identifier: Apache-2.0
"""Check the ordinary CT selector through the Core class on CPU."""
import inspect
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_adapter.infra import registry
from hcu_vllm_das.quantization import ct_aiter_fp8 as fp8, deepseek_v3_fp8_policy as policy
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig as CT,
)

PREFIX = "model.layers.2.mlp.experts"


@pytest.fixture
def case(monkeypatch):
    import vllm.platforms as platforms

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    original = inspect.unwrap(CT.get_quant_method)
    monkeypatch.setattr(CT, "get_quant_method", original)
    monkeypatch.setattr(policy, "_ct_binding", None)

    def bind(owner, name, impl, *, namespace, expected):
        assert owner is CT and name == "get_quant_method" and expected is original
        monkeypatch.setattr(owner, name, impl)

    monkeypatch.setattr(registry, "replace", bind)
    policy._bind_channel_fp8()
    selected = CT.get_quant_method
    policy._bind_channel_fp8()
    assert CT.get_quant_method is selected and selected is not original
    monkeypatch.setattr(fp8.CompressedTensorsMoEMethod, "get_moe_method",
                        staticmethod(lambda *args, **kw: "Core"))
    monkeypatch.setattr(fp8, "require_update_preflight", lambda: None)
    monkeypatch.setattr(fp8.AiterFp8ChannelExperts, "_supports_current_device", staticmethod(lambda: False))
    monkeypatch.setattr(fp8, "adapter_module", lambda name: NS(op_disabled=lambda op: False))
    monkeypatch.setattr(platforms, "current_platform", NS(device_name="hcu"))
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    device = NS(gcnArchName="gfx938:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: device if rank == 1 else None)
    config = NS(load_config=NS(load_format="auto"), parallel_config=NS(pipeline_parallel_size=1),
                offload_config=None, compilation_config=NS(cudagraph_capture_sizes=[1, 16, 32]))
    monkeypatch.setattr(fp8, "get_current_vllm_config_or_none", lambda: config)
    checkpoint = dict(quant_method="compressed-tensors", format="float-quantized", config_groups={
        "group": dict(targets=["Linear"], weights=dict(num_bits=8, type="float", strategy="channel",
                                                      symmetric=True, dynamic=False),
                      input_activations=dict(num_bits=8, type="float", strategy="token",
                                             symmetric=True, dynamic=True))})
    quant = CT.from_config(checkpoint)
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = (
        "gate_proj", "up_proj", "down_proj")
    layer.apply_router_weight_on_input = False
    p = NS(tp_rank=1, tp_size=4, ep_size=1, dp_size=1, pcp_size=1, sp_size=1,
           use_ep=False, enable_eplb=False)
    layer.moe_config = NS(
        moe_parallel_config=p, moe_backend="aiter", in_dtype=torch.bfloat16,
        activation=fp8.MoEActivation.SILU, is_act_and_mul=True, has_bias=False, is_lora_enabled=False,
        num_logical_experts=4, num_experts=4, num_local_experts=4, experts_per_token=2,
        hidden_dim=2048, hidden_dim_unpadded=2048, intermediate_size_per_partition=512,
        intermediate_size_per_partition_unpadded=512, max_num_tokens=32,
        require_partial_expert_execution=False, is_fused_shared_expert_requested=False)
    return NS(checkpoint=checkpoint, quant=quant, layer=layer, moe=layer.moe_config,
              parallel=p, config=config, device=device)


def test_explicit_ct_uses_local_width_and_actual_plan(case, monkeypatch):
    method = case.quant.get_quant_method(case.layer, PREFIX)
    assert type(method) is fp8.CTChannelFp8Method
    calls = []

    def lookup(*args, **kwargs):
        calls.append(args)
        return True, NS(quant_type="fp8_w8a8", solution_type="moe_c", dtype=torch.bfloat16,
                        config=dict(MODE=1, BLOCK_SIZE_M=16), need_shuffle=True, need_shuffle_scale=False)

    monkeypatch.setattr(fp8.aiter_fp8, "_vendor", lambda: NS(
        get_aiter_moe_config=lookup, MoeQuantType=NS(FP8_W8A8="fp8_w8a8")))
    plan = fp8._plan(method.problem, 16)
    assert fp8._plan(method.problem, 16) is plan
    assert calls == [(16, 4, 1024, 2048, 2048, 2, 0, torch.bfloat16, "fp8_w8a8")]
    with pytest.raises(NotImplementedError, match="restart"):
        method.validate_weight_update(case.layer, operation="kernel_reload")


@pytest.mark.parametrize("change", [
    "auto", "deep_gemm", "triton", "master", "disabled", "native", "gfx936", "gfx928",
    "ep", "dp", "pcp", "offload", "ipc", "clamp", "tensor", "block", "int8", "ignore", "specialized",
])
def test_ineligible_preserves_original_ct(case, monkeypatch, change):
    if change in ("auto", "deep_gemm", "triton"):
        case.moe.moe_backend = change
    elif change == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif change == "disabled":
        monkeypatch.setattr(fp8, "adapter_module", lambda name: NS(op_disabled=lambda op: True))
    elif change == "native":
        monkeypatch.setattr(fp8.AiterFp8ChannelExperts, "_supports_current_device", staticmethod(lambda: True))
    elif change.startswith("gfx"):
        case.device.gcnArchName = change
    elif change in ("ep", "dp", "pcp"):
        setattr(case.parallel, change + "_size", 2)
    elif change == "offload":
        case.config.offload_config = NS(uva=NS(cpu_offload_gb=1))
    elif change == "ipc":
        case.config.load_config.load_format = "ipc_cache"
    elif change == "clamp":
        case.layer.swiglu_limit = 7
    elif change in ("tensor", "block"):
        case.quant.target_scheme_map["Linear"]["weights"].strategy = change
    elif change == "int8":
        case.quant.quant_format = "int-quantized"
    elif change == "ignore":
        case.quant.ignore = [f"{PREFIX}.{i}.{proj}_proj" for i in range(4) for proj in ("gate", "up", "down")]
    elif change == "specialized":
        class Specialized(CT):
            pass
        case.quant = Specialized.from_config(case.checkpoint)
    assert case.quant.get_quant_method(case.layer, PREFIX) == "Core"


def test_other_expert_ignore_is_checked_before_binding(case):
    case.quant.ignore = [f"{PREFIX}.3.down_proj"]
    with pytest.raises(ValueError, match="uniform"):
        case.quant.get_quant_method(case.layer, PREFIX)


def test_foreign_ct_selector_is_preserved(monkeypatch):
    def foreign(*args):
        return "foreign"

    monkeypatch.setattr(CT, "get_quant_method", foreign)
    monkeypatch.setattr(policy, "_ct_binding", None)
    policy._bind_channel_fp8()
    assert CT.get_quant_method is foreign


@pytest.mark.parametrize("missing", [True, False])
def test_interior_capture_plan_checked_before_pack(case, monkeypatch, missing):
    method = case.quant.get_quant_method(case.layer, PREFIX)
    monkeypatch.setattr(policy, "check_health", lambda: None)
    monkeypatch.setattr(fp8.aiter_fp8, "prepare_weights", lambda *args: pytest.fail("packed too early"))
    layer = NS(w13_weight=NS(device=NS(index=1)), w2_weight=None, w13_weight_scale=None,
               w2_weight_scale=None, expert_map=None)

    def lookup(problem, tokens):
        if tokens == 16 and missing:
            raise NotImplementedError("no plan")
        return NS(layout_key=tokens == 16)

    monkeypatch.setattr(fp8, "_plan", lookup)
    with pytest.raises(NotImplementedError if missing else ValueError, match="no plan|layout at M=16"):
        method.process_weights_after_loading(layer)
    assert method.prepared is None
