# SPDX-License-Identifier: Apache-2.0
"""Real-HCU parity, HIP Graph replay, and guard tests for unified Humming integration.

Architecture-agnostic: probes runtime HCU arch and Humming FP8 weight support
dynamically so the same suite qualifies gfx936, gfx938, gfx946, and future HCUs.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.hcu


def _detect_hcu_arch() -> str:
    if not (getattr(torch.version, "hip", None) and torch.cuda.is_available()):
        pytest.skip("HCU HIP device not available")
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


@pytest.fixture(scope="module")
def hcu_humming_env():
    arch = _detect_hcu_arch()
    try:
        from hcu_adapter.bridges.vllm_capabilities import supports_humming_fp8_weights
        from hcu_adapter.infra import registry
        from hcu_adapter.kernels import humming_dtk
    except ImportError as exc:
        pytest.skip(f"Humming adapter bridge unavailable: {exc}")

    ok, reason = humming_dtk.check_available(arch)
    if not ok:
        pytest.skip(f"Humming unavailable on {arch}: {reason}")
    if os.environ.get("VLLM_PLUGINS") == "__disabled__":
        os.environ.pop("VLLM_PLUGINS", None)
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins
    from vllm.v1.worker.workspace import init_workspace_manager

    _ = current_platform.device_name
    load_general_plugins()
    init_workspace_manager(torch.device("cuda"))
    bindings = registry.snapshot().get("bindings", {})
    assert "vllm_humming" in bindings, f"vllm_humming bridge not registered: {bindings}"
    return arch, supports_humming_fp8_weights(arch)


def _pack_ct_int4(w_i4: torch.Tensor) -> torch.Tensor:
    u = (w_i4 + 8).to(torch.int32).reshape(*w_i4.shape[:-1], -1, 8)
    packed = torch.zeros(u.shape[:-1], dtype=torch.int32, device=w_i4.device)
    for i in range(8):
        packed |= u[..., i] << (4 * i)
    return packed


def _pack_slimquant_int4(w_i4: torch.Tensor) -> torch.Tensor:
    pairs = w_i4.reshape(*w_i4.shape[:-1], -1, 2)
    hi = (pairs[..., 0] & 0xF) << 4
    lo = pairs[..., 1] & 0xF
    return (hi | lo).to(torch.uint8).view(torch.int8)


def test_humming_int8_linear_parity_and_graph_replay(hcu_humming_env):
    from vllm.model_executor.kernels.linear.int8 import Int8LinearLayerConfig
    from vllm.model_executor.kernels.linear.int8.humming import HummingInt8LinearKernel

    torch.manual_seed(101)
    M, K, N = 16, 512, 1024
    w_i8 = torch.randint(-64, 64, (N, K), dtype=torch.int8, device="cuda")
    w_scale = torch.rand((N, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.005
    from vllm.config import VllmConfig, set_current_vllm_config

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w_i8.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_scale.clone(), requires_grad=False)
    layer.bias = None
    layer.input_scale = None
    layer.input_zero_point = None
    layer.azp_adj = None
    layer.logical_widths = [N]
    layer.input_size = K
    layer.output_size = N
    layer.input_size_per_partition = K
    layer.output_size_per_partition = N
    layer.output_partition_sizes = [N]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False

    cfg = Int8LinearLayerConfig(
        is_static_input_scheme=False,
        is_channelwise=True,
        input_symmetric=True,
    )
    with set_current_vllm_config(VllmConfig()):
        kern = HummingInt8LinearKernel(cfg, ("weight", "weight_scale"))
    kern.process_weights_after_loading(layer)

    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
    y = kern.apply_weights(layer, x)
    ref = x.float() @ (w_i8.float() * w_scale).T
    cos = F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"INT8 linear cosine too low: {cos}"

    static_x = x.clone()
    _ = kern.apply_weights(layer, static_x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = kern.apply_weights(layer, static_x)
    torch.cuda.synchronize()
    x2 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    y2_ref = kern.apply_weights(layer, x2)
    assert (static_y - y2_ref).abs().max().item() == 0.0

    y0 = kern.apply_weights(layer, torch.empty((0, K), dtype=torch.bfloat16, device="cuda"))
    assert y0.shape == (0, N)


def test_humming_fp8_linear_capability_and_parity(hcu_humming_env):
    arch, supports_fp8 = hcu_humming_env
    from vllm.model_executor.kernels.linear.fp8 import Fp8LinearLayerConfig
    from vllm.model_executor.kernels.linear.fp8.humming import HummingFp8LinearKernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticChannelSym,
    )

    supported, reason = HummingFp8LinearKernel.is_supported()
    if not supports_fp8:
        assert not supported, f"FP8 Humming linear must be rejected on {arch}"
        return

    assert supported, f"FP8 Humming linear should be supported on {arch}: {reason}"
    torch.manual_seed(102)
    M, K, N = 16, 512, 1024
    w_fp8 = (torch.randn((N, K), dtype=torch.float32, device="cuda") * 2.0).to(
        torch.float8_e4m3fn
    )
    w_scale = torch.rand((N, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.005
    from vllm.config import VllmConfig, set_current_vllm_config

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w_fp8.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_scale.clone(), requires_grad=False)
    layer.bias = None
    layer.input_scale = None
    layer.logical_widths = [N]
    layer.input_size = K
    layer.output_size = N
    layer.input_size_per_partition = K
    layer.output_size_per_partition = N
    layer.output_partition_sizes = [N]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False

    cfg = Fp8LinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(N, K),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    with set_current_vllm_config(VllmConfig()):
        kern = HummingFp8LinearKernel(cfg, ("weight", "weight_scale"))
    kern.process_weights_after_loading(layer)
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
    y = kern.apply_weights(layer, x)
    ref = x.float() @ (w_fp8.float() * w_scale).T
    cos = F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.995, f"FP8 linear cosine too low: {cos}"

    static_x = x.clone()
    _ = kern.apply_weights(layer, static_x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = kern.apply_weights(layer, static_x)
    torch.cuda.synchronize()
    x2 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.5
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    y2_ref = kern.apply_weights(layer, x2)
    assert (static_y - y2_ref).abs().max().item() == 0.0

    y0 = kern.apply_weights(layer, torch.empty((0, K), dtype=torch.bfloat16, device="cuda"))
    assert y0.shape == (0, N)


@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.parametrize("slimquant", [False, True])
def test_humming_w4a8_moe_parity_and_graph_replay(
    hcu_humming_env, use_ep, slimquant, monkeypatch
):
    from hcu_adapter.kernels import humming_dtk
    from hcu_vllm_das.moe.humming_w4a8 import HcuHummingChannelW4A8MoEMethod

    # This single-device test fabricates EP4 local-expert shards without
    # initializing distributed EP collectives, so keep it on the ordinary
    # Humming MoE path even on images where native MegaMoE is installed.
    monkeypatch.setenv("HCU_DISABLE_OPS", "humming_megamoe")
    monkeypatch.setattr(humming_dtk, "megamoe_available", lambda arch=None: False)
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    torch.manual_seed(202 + int(use_ep) * 10 + int(slimquant))
    E_global = 16 if use_ep else 4
    E_local = 4
    H, I, T, K = 512, 256, 8, 2
    expert_map = None
    if use_ep:
        expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
        expert_map[4:8] = torch.arange(E_local, dtype=torch.int32, device="cuda")

    w13_i4 = torch.randint(-7, 8, (E_local, 2 * I, H), dtype=torch.int32, device="cuda")
    w2_i4 = torch.randint(-7, 8, (E_local, H, I), dtype=torch.int32, device="cuda")
    w13_s = torch.rand((E_local, 2 * I, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.005
    w2_s = torch.rand((E_local, H, 1), dtype=torch.float32, device="cuda") * 0.02 + 0.005

    p = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=4 if use_ep else 1,
        ep_rank=1 if use_ep else 0,
        pcp_size=1,
        pcp_rank=0,
        sp_size=1,
        use_ep=use_ep,
        all2all_backend="allgather_reducescatter" if use_ep else "naive",
        enable_eplb=False,
    )
    moe = FusedMoEConfig(
        num_experts=E_global,
        experts_per_token=K,
        hidden_dim=H,
        intermediate_size=I,
        intermediate_size_per_partition=I,
        num_local_experts=E_local,
        num_logical_experts=E_global,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16,
        max_num_tokens=T,
        moe_parallel_config=p,
        moe_backend="humming",
    )
    method = HcuHummingChannelW4A8MoEMethod(
        None, None, moe, "test.experts", slimquant_format=slimquant
    )
    layer = torch.nn.Module()
    layer.moe_config = moe
    layer.params_dtype = torch.bfloat16
    layer.activation = MoEActivation.SILU
    layer.expert_map = expert_map
    layer.apply_router_weight_on_input = False

    if slimquant:
        layer.w13_weight = torch.nn.Parameter(_pack_slimquant_int4(w13_i4), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(_pack_slimquant_int4(w2_i4), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_s / 16.0, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_s / 16.0, requires_grad=False)
        method.packed = None
    else:
        layer.w13_weight_packed = torch.nn.Parameter(_pack_ct_int4(w13_i4), requires_grad=False)
        layer.w2_weight_packed = torch.nn.Parameter(_pack_ct_int4(w2_i4), requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_s.clone(), requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_s.clone(), requires_grad=False)
        method.packed = None
    layer.w13_input_scale = None
    layer.w2_input_scale = None
    method.process_weights_after_loading(layer)
    assert method._megamoe_active is False

    x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.5
    topk_ids = torch.randint(0, E_global, (T, K), dtype=torch.int32, device="cuda")
    if use_ep:
        topk_ids[0, 0] = 5
        topk_ids[-1] = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    topk_weights = torch.softmax(torch.randn((T, K), dtype=torch.float32, device="cuda"), dim=-1)

    w13_f = w13_i4.float() * w13_s
    w2_f = w2_i4.float() * w2_s
    ref = torch.zeros((T, H), dtype=torch.float32, device="cuda")
    for t in range(T):
        for k in range(K):
            e = int(topk_ids[t, k].item())
            le = e if expert_map is None else int(expert_map[e].item())
            if le < 0:
                continue
            h = x[t].float() @ w13_f[le].T
            act = F.silu(h[:I]) * h[I:]
            ref[t] += (act @ w2_f[le].T) * topk_weights[t, k].float()

    vcfg = VllmConfig()
    with set_forward_context(None, vcfg):
        out = method.apply(layer, x, topk_weights, topk_ids)
    assert torch.isfinite(out).all()
    cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.998, f"W4A8 MoE (use_ep={use_ep}, slimquant={slimquant}) cos={cos}"
    if use_ep:
        assert out[-1].abs().max().item() == 0.0

    static_x = x.clone()
    with set_forward_context(None, vcfg):
        _ = method.apply(layer, static_x, topk_weights, topk_ids)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with set_forward_context(None, vcfg):
            static_out = method.apply(layer, static_x, topk_weights, topk_ids)
    torch.cuda.synchronize()
    x2 = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.5
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    with set_forward_context(None, vcfg):
        ref2 = method.apply(layer, x2, topk_weights, topk_ids)
    assert (static_out - ref2).abs().max().item() == 0.0


def test_humming_master_and_kill_switch_rollback(hcu_humming_env):
    _ = hcu_humming_env
    base_env = {k: v for k, v in os.environ.items() if k != "VLLM_PLUGINS"}
    base_env.pop("VLLM_HCU_USE_CUSTOM_OPS", None)
    base_env.pop("HCU_DISABLE_OPS", None)
    from concurrent.futures import ThreadPoolExecutor

    cases = (
        ({}, True),
        ({"VLLM_HCU_USE_CUSTOM_OPS": "0"}, False),
        ({"HCU_DISABLE_OPS": "vllm_humming"}, False),
    )

    def _run(case):
        extra, expect_present = case
        env = dict(base_env, **extra)
        check = "in" if expect_present else "not in"
        code = (
            "from vllm.platforms import current_platform; "
            "_ = current_platform.device_name; "
            "from vllm.plugins import load_general_plugins; load_general_plugins(); "
            "from hcu_adapter.infra import registry; "
            "bindings = registry.snapshot().get('bindings', {}); "
            f"assert 'vllm_humming' {check} bindings, bindings"
        )
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        return extra, res

    with ThreadPoolExecutor(max_workers=3) as pool:
        for extra, res in pool.map(_run, cases):
            assert res.returncode == 0, f"extra={extra}: {res.stdout}\n{res.stderr}"

