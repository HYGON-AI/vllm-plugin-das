# SPDX-License-Identifier: Apache-2.0
"""Offline compact candidate refinement; exact greedy decision only, no hook."""
import torch
import triton
import triton.language as tl
from .low_latency_head_certified_candidate import input_bounds, screen
from .low_latency import _skinny_projection


@triton.jit
def lower_max_zero(L, MAX, COUNT, M: tl.constexpr, TILES: tl.constexpr, BT: tl.constexpr):
    m = tl.program_id(0)
    i = tl.arange(0, BT)
    values = tl.load(L + m * TILES + i, i < TILES, -float('inf'))
    tl.store(MAX + m, tl.max(values, 0))
    if m == 0: tl.store(COUNT, 0)


@triton.jit
def compact(C, B, MAX, COUNT, IDS, Y, SELECTED,
            M: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr, BS: tl.constexpr):
    n = tl.program_id(0) * BS + tl.arange(0, BS)
    active = tl.full((BS,), False, tl.int1)
    for m in tl.static_range(M):
        center = tl.load(C + m * N + n, n < N, 0)
        radius = tl.load(B + m * N + n, n < N, 0)
        lower = tl.load(MAX + m)
        selected = (n < N) & (center + radius >= lower)
        active |= selected
        tl.store(SELECTED + m * N + n, selected, n < N)
        tl.store(Y + m * N + n, -float('inf'), n < N)
    offset = tl.cumsum(active.to(tl.int32), 0) - 1
    count = tl.sum(active.to(tl.int32), 0)
    if count > 0:
        base = tl.atomic_add(COUNT, count, sem='relaxed')
        tl.store(IDS + base + offset, n, active & (base + offset < CAP))


@triton.jit
def compact_refine(X, W, IDS, COUNT, Y,
                   M: tl.constexpr, N: tl.constexpr, SX: tl.constexpr,
                   CAP: tl.constexpr, BN: tl.constexpr):
    count = tl.load(COUNT)
    if (count <= CAP) & (tl.program_id(0) * BN < count):
        pos = tl.program_id(0) * BN + tl.arange(0, BN)
        n = tl.load(IDS + pos, pos < count, 0)
        m = tl.arange(0, 16)
        k = tl.arange(0, 128)
        acc = tl.zeros((16, BN), tl.float32)
        for base in range(0, 2048, 128):
            x = tl.load(X + m[:, None] * SX + base + k[None, :], m[:, None] < M, 0)
            w = tl.load(W + n[None, :] * 2048 + base + k[:, None], pos[None, :] < count, 0)
            acc += tl.dot(x, w)
        tl.store(Y + m[:, None] * N + n[None, :], acc,
                 (m[:, None] < M) & (pos[None, :] < count))


@triton.jit
def fallback(X, W, COUNT, Y, M: tl.constexpr, N: tl.constexpr, SX: tl.constexpr, CAP: tl.constexpr):
    if tl.load(COUNT) > CAP:
        _skinny_projection(X, W, Y, M, N, 2048, SX, 2048)


@triton.jit
def refine_or_fallback(X, W, IDS, COUNT, Y,
                       M: tl.constexpr, N: tl.constexpr, SX: tl.constexpr,
                       CAP: tl.constexpr, BN: tl.constexpr):
    count = tl.load(COUNT)
    if count > CAP:
        _skinny_projection(X, W, Y, M, N, 2048, SX, 2048)
    else:
        compact_refine(X, W, IDS, COUNT, Y, M, N, SX, CAP, BN)


def project(x, weight, bank, *, diagnostics=False, bn=16, cap=8192, screen_bn=64, screen_bk=256, screen_warps=4, screen_stages=2, merge_tail=True):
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
    lower = torch.empty((m, triton.cdiv(n, screen_bn)), device=x.device, dtype=torch.float32)
    maximum = torch.empty((m,), device=x.device, dtype=torch.float32)
    count = torch.empty((1,), device=x.device, dtype=torch.int32)
    ids = torch.empty((cap,), device=x.device, dtype=torch.int32)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    selected = torch.empty((m, n), device=x.device, dtype=torch.bool)
    input_bounds[(m,)](x, q, qs, stats, m, x.stride(0), num_warps=4, enable_fp_fusion=False)
    screen[(triton.cdiv(n, screen_bn),)](q, qw, qs, ws, e, r, stats, center, radius, lower, m, n, screen_bn, screen_bk,
                                num_warps=screen_warps, num_stages=screen_stages, enable_fp_fusion=False)
    lower_max_zero[(m,)](lower, maximum, count, m, lower.shape[1], triton.next_power_of_2(lower.shape[1]), num_warps=4)
    compact[(triton.cdiv(n, 1024),)](center, radius, maximum, count, ids, y, selected, m, n, cap, 1024, num_warps=4)
    if merge_tail:
        refine_or_fallback[(max(triton.cdiv(n, 64), triton.cdiv(cap, bn)),)](x, weight, ids, count, y, m, n, x.stride(0), cap, bn,
                num_warps=2, num_stages=1)
    else:
        compact_refine[(triton.cdiv(cap, bn),)](x, weight, ids, count, y, m, n, x.stride(0), cap, bn,
                                             num_warps=2, num_stages=1)
        fallback[(triton.cdiv(n, 64),)](x, weight, count, y, m, n, x.stride(0), cap,
                                      num_warps=2, num_stages=1)
    return (y, center, radius, selected) if diagnostics else y
