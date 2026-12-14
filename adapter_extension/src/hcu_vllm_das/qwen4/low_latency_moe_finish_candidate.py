# SPDX-License-Identifier: Apache-2.0
"""Tiny MoE final reduction and shared addition, preserving BF16 boundaries."""
import torch
import triton
import triton.language as tl
from .low_latency_int8_packed_swizzle_candidate import _dot4


@triton.jit
def moe_sum_shared(X, SHARED, Y, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    n = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # Match Core's sequential FP32 accumulation rather than changing its order.
    for route in tl.static_range(8):
        acc += tl.load(X + (token * 8 + route) * 2048 + n).to(tl.float32)
    routed = acc.to(tl.bfloat16).to(tl.float32)
    shared = tl.load(SHARED + token * 2048 + n).to(tl.float32)
    tl.store(Y + token * 2048 + n, shared + routed)


@triton.jit
def packed_down_sum_shared(Q, QS, W, WS, IDS, TW, SHARED, OUT, BN: tl.constexpr):
    token = tl.program_id(1)
    r = tl.arange(0, 8)
    routes = token * 8 + r
    experts = tl.load(IDS + routes)
    valid = (experts >= 0) & (experts < 256)
    experts = tl.where(valid, experts, 0).to(tl.int32)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    w = tl.load(W + experts[:, None, None] * (2048 * 128)
                + n[None, :, None] * 128 + k[None, None, :], valid[:, None, None], 0)
    q = tl.load(Q + routes[:, None] * 128 + k[None, :])
    acc = tl.sum(_dot4(w, q[:, None, :]), axis=2).to(tl.float32)
    sx = tl.load(QS + routes)
    ws = tl.load(WS + experts[:, None] * 2048 + n[None, :], valid[:, None], 0)
    tw = tl.load(TW + routes)
    route_output = (((acc * sx[:, None]) * ws) * tw[:, None]).to(tl.bfloat16).to(tl.float32)
    # Match the retained tiny-M path's reduction and its BF16 output boundary.
    routed = tl.sum(route_output, axis=0).to(tl.bfloat16).to(tl.float32)
    shared = tl.load(SHARED + token * 2048 + n).to(tl.float32)
    tl.store(OUT + token * 2048 + n, shared + routed)


def moe(x, gate, w1, w2, s1, s2, up, ups, down, downs, shared_gate,
        *, renormalize=True, padding=None, sum_block=256, sum_warps=4, pair_quant=False):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from .low_latency_route_dual_quant_candidate import quantize
    from .low_latency_w8a8 import _small_mm
    from .low_latency_w8a8_shared import shared_silu_quant
    from .low_latency_shared_down_gate import shared_down_gate_mm
    from .low_latency_w8a8_fused import fused_silu_quant
    from .low_latency_int8_packed_swizzle_candidate import packed_gate_route_swizzle, packed_down_route_swizzle
    m = x.shape[0]
    logits = rocm_unquantized_gemm_impl(x, gate)
    dq, ds, rq, rs, weights, ids = quantize(x, logits, renormalize=renormalize, padding=padding)
    shared_up = _small_mm(dq, up, ds, ups, x.dtype)
    if not pair_quant:
        sq, ss = shared_silu_quant(shared_up)
        shared = shared_down_gate_mm(sq, ss, down, downs, x, shared_gate, bn=16, warps=4)
    first = torch.empty((m * 8, 1024), device=x.device, dtype=x.dtype)
    packed_gate_route_swizzle[(256, m * 8)](rq.view(torch.int32), rs, w1.view(torch.int32), s1,
                                          ids, first, 4, m, True, num_warps=1)
    if pair_quant:
        from .low_latency_moe_pair_quant_candidate import quantize_pair
        sq, ss, bq, bs = quantize_pair(shared_up, first)
        shared = shared_down_gate_mm(sq, ss, down, downs, x, shared_gate, bn=16, warps=4)
    else:
        bq, bs = fused_silu_quant(first)
    out = torch.empty_like(x)
    if m <= 2:
        packed_down_sum_shared[(256, m)](bq.view(torch.int32), bs, w2.view(torch.int32), s2,
                                        ids, weights, shared, out, 8, num_warps=4)
    else:
        second = torch.empty((m, 8, 2048), device=x.device, dtype=x.dtype)
        packed_down_route_swizzle[(128, m * 8)](bq.view(torch.int32), bs, w2.view(torch.int32), s2,
                                              ids, weights, second, 16, m, True, num_warps=4)
        moe_sum_shared[(2048 // sum_block, m)](second, shared, out, sum_block, num_warps=sum_warps)
    return out
