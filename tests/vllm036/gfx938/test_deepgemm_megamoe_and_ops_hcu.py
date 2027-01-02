# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real gfx938 HCU parity and changed-input HIP Graph replay tests."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.hcu, pytest.mark.gfx938]


@pytest.fixture(scope="module")
def hcu_gfx938():
    if not (torch.version.hip and torch.cuda.is_available()):
        pytest.fail("gfx938 HCU device required")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
    assert arch == "gfx938", f"Expected gfx938, got {arch}"
    prev_plugins = os.environ.get("VLLM_PLUGINS")
    if prev_plugins == "__disabled__":
        os.environ.pop("VLLM_PLUGINS", None)
    try:
        from vllm.platforms import current_platform
        from vllm.plugins import load_general_plugins

        _ = current_platform.device_name
        load_general_plugins()
        yield arch
    finally:
        if prev_plugins is not None:
            os.environ["VLLM_PLUGINS"] = prev_plugins


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("use_expert_map", [False, True])
def test_lightop_ep_scatter_and_gather_parity_and_graph_replay(hcu_gfx938, dtype, use_expert_map):
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        ep_gather as core_gather,
        ep_scatter as core_scatter,
    )
    from hcu_vllm_das.moe.lightop_ep_permute import ep_gather_fast, ep_scatter_fast, warmup

    assert warmup() is True
    M, K, E_local, topk = 32, 256, 8, 4
    E_global = E_local * 2 if use_expert_map else E_local
    expert_map = None
    if use_expert_map:
        expert_map = torch.full((E_global,), -1, dtype=torch.int32, device="cuda")
        expert_map[E_local:] = torch.arange(E_local, dtype=torch.int32, device="cuda")
    aligned = E_local * 256
    if dtype == torch.float8_e4m3fn:
        x = (torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 2.0).to(dtype)
    else:
        x = torch.randint(-64, 64, (M, K), dtype=dtype, device="cuda")
    xs = torch.rand((M, 1), dtype=torch.float32, device="cuda") * 0.1 + 0.01
    topk_ids = torch.randint(0, E_global, (M, topk), dtype=torch.int32, device="cuda")
    topk_ids[0, 0] = -1  # explicit padding slot
    topk_w = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device="cuda"), dim=-1)
    mapped_for_count = expert_map[topk_ids.clamp(min=0)] if expert_map is not None else topk_ids
    mapped_for_count = torch.where(topk_ids >= 0, mapped_for_count, torch.full_like(mapped_for_count, -1))
    valid_local = mapped_for_count[mapped_for_count >= 0]
    counts = torch.bincount(valid_local, minlength=E_local).to(torch.int32)
    counts_snap = counts.clone()

    q_lo = torch.zeros((aligned, K), dtype=dtype, device="cuda")
    s_lo = torch.zeros((aligned, 1), dtype=torch.float32, device="cuda")
    m_lo = torch.full((aligned,), -1, dtype=torch.int32, device="cuda")
    idx_lo = torch.empty((M, topk), dtype=torch.int32, device="cuda")
    starts_lo = torch.empty((E_local,), dtype=torch.int32, device="cuda")
    out_lo = torch.empty((M, K), dtype=torch.bfloat16, device="cuda")

    q_ref = torch.zeros_like(q_lo)
    s_ref = torch.zeros_like(s_lo)
    m_ref = torch.full_like(m_lo, -1)
    idx_ref = torch.full_like(idx_lo, -1)
    starts_ref = torch.empty_like(starts_lo)
    out_ref = torch.empty_like(out_lo)

    def run_fast():
        m_lo.fill_(-1)
        ep_scatter_fast(
            recv_x=x, recv_x_scale=xs, recv_topk=topk_ids,
            num_recv_tokens_per_expert=counts, expert_start_loc=starts_lo,
            expert_map=expert_map, output_tensor=q_lo, output_tensor_scale=s_lo,
            m_indices=m_lo, output_index=idx_lo, align_m=256, block_size=128,
        )
        dq = (q_lo.float() * s_lo).to(torch.bfloat16)
        ep_gather_fast(
            input_tensor=dq, recv_topk_ids=topk_ids, recv_topk_weight=topk_w,
            input_index=idx_lo, expert_map=expert_map, output_tensor=out_lo,
        )

    def run_core():
        m_ref.fill_(-1)
        core_scatter(
            recv_x=x, recv_x_scale=xs, recv_topk=topk_ids,
            num_recv_tokens_per_expert=counts, expert_start_loc=starts_ref,
            expert_map=expert_map, output_tensor=q_ref, output_tensor_scale=s_ref,
            m_indices=m_ref, output_index=idx_ref, align_m=256, block_size=K,
        )
        dq = (q_ref.float() * s_ref).to(torch.bfloat16)
        core_gather(
            input_tensor=dq, recv_topk_ids=topk_ids, recv_topk_weight=topk_w,
            input_index=idx_ref, expert_map=expert_map, output_tensor=out_ref,
        )

    run_fast()
    run_core()
    torch.cuda.synchronize()
    assert torch.equal(counts, counts_snap), "caller counts must not be mutated"
    assert torch.equal(starts_lo, starts_ref), "expert_start_loc must match Core ep_scatter"
    assert torch.equal(m_lo, m_ref), "m_indices must match Core ep_scatter"
    assert _cos(out_lo, out_ref) > 0.99999

    # Capture HIP Graph, mutate inputs + topk_ids + counts, replay, and compare!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_fast()
    if dtype == torch.float8_e4m3fn:
        x.copy_((torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 3.0).to(dtype))
    else:
        x.copy_(torch.randint(-64, 64, (M, K), dtype=dtype, device="cuda"))
    xs.copy_(torch.rand((M, 1), dtype=torch.float32, device="cuda") * 0.2 + 0.02)
    new_topk = torch.randint(0, E_global, (M, topk), dtype=torch.int32, device="cuda")
    new_topk[-1, -1] = -1
    topk_ids.copy_(new_topk)
    mapped2 = expert_map[new_topk.clamp(min=0)] if expert_map is not None else new_topk
    mapped2 = torch.where(new_topk >= 0, mapped2, torch.full_like(mapped2, -1))
    counts.copy_(torch.bincount(mapped2[mapped2 >= 0], minlength=E_local).to(torch.int32))
    g.replay()
    run_core()
    torch.cuda.synchronize()
    assert torch.equal(starts_lo, starts_ref)
    assert torch.equal(m_lo, m_ref)
    assert _cos(out_lo, out_ref) > 0.99999


def test_deepgemm_masked_fp8_act_quant_fused_parity_and_graph_replay(hcu_gfx938):
    import deepgemm
    from lightop import activation as lo_act

    E, T, N, K = 8, 64, 512, 1024
    x_f = torch.randn((E, T, K), dtype=torch.bfloat16, device="cuda") * 0.5
    x_s = (x_f.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp(min=1e-6)
    x_q = (x_f.float() / x_s).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_f = torch.randn((E, 2 * N, K), dtype=torch.bfloat16, device="cuda") * 0.05
    w_s = (w_f.abs().amax(dim=-1).float() / 448.0).clamp(min=1e-6)
    w_q = (w_f.float() / w_s.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    w_p = deepgemm.marlin_fp8_masked_weight(w_q)
    counts = torch.tensor([16, 0, 24, 8, 32, 4, 12, 20], dtype=torch.int32, device="cuda")

    ws_u = torch.empty((E, T, 2 * N), dtype=torch.bfloat16, device="cuda")
    ws_f = torch.empty((E, T, N), dtype=torch.bfloat16, device="cuda")
    q_f = torch.empty((E, T, N), dtype=torch.float8_e4m3fn, device="cuda")
    s_f = torch.empty((E, T, 1), dtype=torch.float32, device="cuda")

    def run_fused():
        deepgemm.m_grouped_fp8_gemm_nt_masked_act_quant_fused(
            (x_q, x_s), (w_p, w_s), (q_f, s_f), counts, 16,
            activation="swiglu", workspace=ws_f,
        )

    run_fused()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_fused()

    # Mutate inputs + counts and replay
    x_f2 = torch.randn((E, T, K), dtype=torch.bfloat16, device="cuda") * 0.7
    x_s2 = (x_f2.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp(min=1e-6)
    x_q.copy_((x_f2.float() / x_s2).clamp(-448, 448).to(torch.float8_e4m3fn))
    x_s.copy_(x_s2)
    counts.copy_(torch.tensor([8, 12, 0, 20, 4, 16, 28, 10], dtype=torch.int32, device="cuda"))
    g.replay()

    deepgemm.m_grouped_fp8_gemm_nt_masked((x_q, x_s.squeeze(-1)), (w_p, w_s), ws_u, counts, 16)
    q_u, s_u = lo_act.fuse_silu_mul_fp8_quant_ep(ws_u, fp8type=0, tokens_per_expert=counts, limit=None)
    torch.cuda.synchronize()
    q_u3 = q_u.view(E, T, N)
    s_u3 = s_u.view(E, T, 1)
    for e_idx, c in enumerate(counts.tolist()):
        if c > 0:
            ref_dq = q_u3[e_idx, :c].float() * s_u3[e_idx, :c]
            fus_dq = q_f[e_idx, :c].float() * s_f[e_idx, :c]
            assert _cos(ref_dq, fus_dq) > 0.999


def test_aiter_topk_softmax_parity_and_graph_replay(hcu_gfx938, monkeypatch):
    from vllm.model_executor.layers.fused_moe.router import fused_topk_router as mod
    from hcu_vllm_das import router_topk_softmax as aiter_mod

    monkeypatch.setattr(mod, "vllm_topk_softmax", mod.vllm_topk_softmax)
    assert aiter_mod.install() is True

    # Empty batch (rows == 0) must safely early-return on real HCU.
    torch.ops.vllm.hcu_aiter_topk_softmax(
        torch.empty((0, 8), dtype=torch.float32, device="cuda"),
        torch.empty((0, 8), dtype=torch.int32, device="cuda"),
        torch.empty((0, 8), dtype=torch.int32, device="cuda"),
        torch.empty((0, 64), dtype=torch.float32, device="cuda"),
        True,
    )

    # Verify both non-power-of-2 (60, 72, 160) and power-of-2 (256) expert counts.
    for E in (60, 72, 160, 256):
        M, topk = 16, 8
        logits = torch.randn((M, E), dtype=torch.float32, device="cuda")
        w_fast = torch.empty((M, topk), dtype=torch.float32, device="cuda")
        i_fast = torch.empty((M, topk), dtype=torch.int32, device="cuda")
        s_fast = torch.empty((M, topk), dtype=torch.int32, device="cuda")
        w_ref = torch.empty_like(w_fast)
        i_ref = torch.empty_like(i_fast)
        s_ref = torch.empty_like(s_fast)

        mod.vllm_topk_softmax(w_fast, i_fast, s_fast, logits, True)
        mod.vllm_topk_softmax._hcu_original(w_ref, i_ref, s_ref, logits, True)
        torch.cuda.synchronize()
        assert torch.equal(i_fast, i_ref), f"topk indices mismatch for E={E}"
        assert torch.allclose(w_fast, w_ref, atol=1e-5, rtol=1e-5), f"weights mismatch for E={E}"

    M, E, topk = 16, 256, 8
    logits = torch.randn((M, E), dtype=torch.float32, device="cuda")
    w_fast = torch.empty((M, topk), dtype=torch.float32, device="cuda")
    i_fast = torch.empty((M, topk), dtype=torch.int32, device="cuda")
    s_fast = torch.empty((M, topk), dtype=torch.int32, device="cuda")

    w_ref = torch.empty_like(w_fast)
    i_ref = torch.empty_like(i_fast)
    s_ref = torch.empty_like(s_fast)

    mod.vllm_topk_softmax(w_fast, i_fast, s_fast, logits, True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.vllm_topk_softmax(w_fast, i_fast, s_fast, logits, True)

    logits.copy_(torch.randn((M, E), dtype=torch.float32, device="cuda") * 2.0)
    g.replay()
    mod.vllm_topk_softmax._hcu_original(w_ref, i_ref, s_ref, logits, True)
    torch.cuda.synchronize()
    assert torch.equal(i_fast, i_ref)
    assert torch.allclose(w_fast, w_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_fp8", [True, False])
def test_fused_gate_and_gated_norm_quant_parity_and_graph_replay(hcu_gfx938, in_dtype, is_fp8):
    from vllm import _custom_ops as ops
    from hcu_vllm_das.attention import fused_gate_quant as gate_mod
    from hcu_vllm_das.attention import fused_gated_norm_quant as norm_mod
    from hcu_vllm_das.rms_norm_gated import _hcu_lightop_qwen_rmsnorm_gated_impl

    gate_mod._ensure_op_registered()
    norm_mod._ensure_op_registered()

    # 1. Fused sigmoid gate + quant (non-power-of-2 width W=3072 + changed-input graph replay)
    M, W = 16, 3072
    y = torch.randn((M, W), dtype=in_dtype, device="cuda")
    gate = torch.randn((M, W), dtype=in_dtype, device="cuda")
    q_out, s_out = torch.ops.vllm.hcu_sigmoid_mul_dynamic_quant(y, gate, is_fp8)
    torch.cuda.synchronize()

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        qg, sg = torch.ops.vllm.hcu_sigmoid_mul_dynamic_quant(y, gate, is_fp8)
    y.copy_(torch.randn_like(y) * 1.5)
    gate.copy_(torch.randn_like(gate))
    g1.replay()
    torch.cuda.synchronize()

    z_ref = y * torch.sigmoid(gate)
    if is_fp8:
        rq, rs = ops.scaled_fp8_quant(z_ref, use_per_token_if_dynamic=True)
    else:
        rq, rs, _ = ops.scaled_int8_quant(z_ref)
    assert _cos(qg.float() * sg, rq.float() * rs) > 0.9995

    # 2. Fused GDN per-head gated RMSNorm + quant (including strided z slice + graph replay)
    H, D = 16, 128
    x = torch.randn((M, H, D), dtype=in_dtype, device="cuda")
    z_parent = torch.randn((M, H * 2, D), dtype=in_dtype, device="cuda")
    z = z_parent[:, H:, :]  # intentionally non-contiguous strided view!
    assert not z.is_contiguous()
    w = torch.randn((D,), dtype=in_dtype, device="cuda") + 1.0

    _, _ = torch.ops.vllm.hcu_gated_rmsnorm_dynamic_quant(x, z, w, 1e-6, is_fp8)
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        qn, sn = torch.ops.vllm.hcu_gated_rmsnorm_dynamic_quant(x, z, w, 1e-6, is_fp8)
    x.copy_(torch.randn_like(x) * 1.3)
    z_parent.copy_(torch.randn_like(z_parent))
    g2.replay()
    torch.cuda.synchronize()

    y_ref = _hcu_lightop_qwen_rmsnorm_gated_impl(x, z.contiguous(), w, 1e-6).reshape(M, H * D)
    if is_fp8:
        rq2, rs2 = ops.scaled_fp8_quant(y_ref, use_per_token_if_dynamic=True)
    else:
        rq2, rs2, _ = ops.scaled_int8_quant(y_ref)
    assert _cos(qn.float() * sn, rq2.float() * rs2) > 0.9995
