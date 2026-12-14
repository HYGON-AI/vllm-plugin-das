# SPDX-License-Identifier: Apache-2.0
"""Offline greedy-head screening experiment; never produces full exact logits.

The approximate INT8 dot is an interval center. A conservative norm bound
selects every row that could beat the maximum lower bound. Selected rows use
the original BF16 skinny projection arithmetic. This file has no serving hook.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def weight_bounds(W, QW, WS, E, R, N: tl.constexpr):
    n = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = tl.arange(0, 2048)
    w = tl.load(W + n[:, None] * 2048 + k[None, :], n[:, None] < N, 0).to(tl.float32)
    q = tl.load(QW + n[:, None] * 2048 + k[None, :], n[:, None] < N, 0).to(tl.float32)
    scale = tl.load(WS + n, n < N, 0)
    approx = q * scale[:, None]
    error = w - approx
    # Inflate reductions/rounding; E bounds ||W - QW*WS||_2, R bounds ||W||_2.
    radius = tl.sqrt(tl.sum(error * error, 1)) * 1.01 + tl.sqrt(tl.sum(w * w, 1)) * 0.000001
    norm = tl.sqrt(tl.sum(w * w, 1)) * 1.01
    tl.store(E + n, radius, n < N)
    tl.store(R + n, norm, n < N)


@triton.jit
def input_bounds(X, QX, XS, S, M: tl.constexpr, SX: tl.constexpr):
    m = tl.program_id(0)
    k = tl.arange(0, 2048)
    x = tl.load(X + m * SX + k).to(tl.float32)
    q = tl.load(QX + m * 2048 + k).to(tl.float32)
    scale = tl.load(XS + m)
    approx = q * scale
    error = x - approx
    norm = tl.sqrt(tl.sum(x * x, 0)) * 1.01
    delta = tl.sqrt(tl.sum(error * error, 0)) * 1.01 + norm * 0.000001
    tl.store(S + m * 2, norm)
    tl.store(S + m * 2 + 1, delta)


@triton.jit
def screen(Q, W, QS, WS, E, R, S, C, B, L,
           M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    mi = tl.arange(0, 16)
    ni = tl.program_id(0) * BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.int32)
    for base in range(0, 2048, BK):
        q = tl.load(Q + mi[:, None] * 2048 + base + ki[None, :], mi[:, None] < M, 0)
        w = tl.load(W + ni[None, :] * 2048 + base + ki[:, None], ni[None, :] < N, 0)
        acc += tl.dot(q, w)
    qs = tl.load(QS + mi, mi < M, 0)
    ws = tl.load(WS + ni, ni < N, 0)
    center = (acc.to(tl.float32) * qs[:, None]) * ws[None, :]
    e = tl.load(E + ni, ni < N, 0)
    r = tl.load(R + ni, ni < N, 0)
    xn = tl.load(S + mi * 2, mi < M, 0)
    dx = tl.load(S + mi * 2 + 1, mi < M, 0)
    # ||xW - qx*qw*sx*sw|| <= ||x||*||dW|| + ||dx||*(||W||+||dW||).
    # 2^-10 * ||x||*||W|| generously covers <=2048 FP32 accumulations
    # and INT32->FP32/dequant arithmetic. Then cover BF16 output rounding.
    delta = xn[:, None] * e[None, :] + dx[:, None] * (r[None, :] + e[None, :])
    delta += (xn[:, None] * r[None, :]) * 0.0009765625
    delta += (tl.abs(center) + delta) * 0.003921568627451 + 1.0e-35
    # Norm-square underflow must broaden admission rather than drop a winner.
    delta = tl.where(xn[:, None] < 1.0e-12, float('inf'), delta)
    valid = (mi[:, None] < M) & (ni[None, :] < N)
    tl.store(C + mi[:, None] * N + ni[None, :], center, valid)
    tl.store(B + mi[:, None] * N + ni[None, :], delta, valid)
    lower = tl.max(tl.where(ni[None, :] < N, center - delta, -float('inf')), 1)
    tl.store(L + mi * tl.cdiv(N, BN) + tl.program_id(0), lower, mi < M)


@triton.jit
def lower_max(L, MAX, M: tl.constexpr, TILES: tl.constexpr, BT: tl.constexpr):
    m = tl.program_id(0)
    i = tl.arange(0, BT)
    values = tl.load(L + m * TILES + i, i < TILES, -float('inf'))
    tl.store(MAX + m, tl.max(values, 0))


@triton.jit
def refine(X, W, C, B, MAX, Y, SELECTED, M: tl.constexpr, N: tl.constexpr, SX: tl.constexpr):
    mi = tl.arange(0, 16)
    ni = tl.program_id(0) * 64 + tl.arange(0, 64)
    ki = tl.arange(0, 128)
    valid = (mi[:, None] < M) & (ni[None, :] < N)
    center = tl.load(C + mi[:, None] * N + ni[None, :], valid, 0)
    radius = tl.load(B + mi[:, None] * N + ni[None, :], valid, 0)
    lower = tl.load(MAX + mi, mi < M, 0)
    selected = valid & (center + radius >= lower[:, None])
    tl.store(SELECTED + mi[:, None] * N + ni[None, :], selected, valid)
    # Whole block can skip its BF16 weights. Masked rows preserve tile/dot and
    # K128 accumulation order for the positions that are selected.
    active_n = tl.sum(selected.to(tl.int32), 0) > 0
    if tl.sum(active_n.to(tl.int32), 0) > 0:
        acc = tl.zeros((16, 64), tl.float32)
        for base in range(0, 2048, 128):
            x = tl.load(X + mi[:, None] * SX + base + ki[None, :], mi[:, None] < M, 0)
            w = tl.load(W + ni[None, :] * 2048 + base + ki[:, None], active_n[None, :], 0)
            acc += tl.dot(x, w)
        result = tl.where(selected, acc, -float('inf'))
    else:
        result = tl.full((16, 64), -float('inf'), tl.float32)
    tl.store(Y + mi[:, None] * N + ni[None, :], result, valid)


def prepare(weight):
    from .low_latency_int8_head_candidate import quantize_weight
    qw, ws = quantize_weight(weight)
    n = weight.shape[0]
    e = torch.empty((n,), device=weight.device, dtype=torch.float32)
    r = torch.empty_like(e)
    weight_bounds[(triton.cdiv(n, 4),)](weight, qw, ws, e, r, n, num_warps=4, enable_fp_fusion=False)
    return qw, ws, e, r


def project(x, weight, bank, *, diagnostics=False):
    from vllm import _custom_ops as ops
    m, k = x.shape
    n = weight.shape[0]
    assert m in (2, 3, 4) and k == 2048 and weight.shape == (n, k)
    assert x.dtype == weight.dtype == torch.bfloat16 and weight.is_contiguous()
    qw, ws, e, r = bank
    q, qs, _ = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
    stats = torch.empty((m, 2), device=x.device, dtype=torch.float32)
    center = torch.empty((m, n), device=x.device, dtype=torch.float32)
    radius = torch.empty_like(center)
    lower = torch.empty((m, triton.cdiv(n, 64)), device=x.device, dtype=torch.float32)
    maximum = torch.empty((m,), device=x.device, dtype=torch.float32)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    selected = torch.empty((m, n), device=x.device, dtype=torch.bool)
    input_bounds[(m,)](x, q, qs, stats, m, x.stride(0), num_warps=4, enable_fp_fusion=False)
    screen[(triton.cdiv(n, 64),)](q, qw, qs, ws, e, r, stats, center, radius, lower, m, n, 64, 256,
                                num_warps=4, num_stages=2, enable_fp_fusion=False)
    lower_max[(m,)](lower, maximum, m, lower.shape[1], triton.next_power_of_2(lower.shape[1]), num_warps=4)
    refine[(triton.cdiv(n, 64),)](x, weight, center, radius, maximum, y, selected, m, n, x.stride(0),
                               num_warps=2, num_stages=1)
    return (y, center, radius, selected) if diagnostics else y
