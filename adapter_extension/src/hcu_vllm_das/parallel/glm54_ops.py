# SPDX-License-Identifier: Apache-2.0
"""gfx938 projections and token dispatch for GLM Loop channel W4A8."""
from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .glm54_ct import masked_mm
from .minimax31_blas import _solution, native_mm


@triton.jit
def _quant(X, Q, S, COUNTS, M, K: tl.constexpr, BLOCK: tl.constexpr,
           SWIGLU: tl.constexpr, EXPERT: tl.constexpr):
    row = tl.program_id(0)
    if EXPERT:
        if row % M >= tl.load(COUNTS + row // M):
            return
    cols = tl.arange(0, BLOCK)
    start = row.to(tl.int64) * K
    if SWIGLU:
        gate = tl.load(X + start * 2 + cols, cols < K, 0.).to(tl.float32)
        up = tl.load(X + start * 2 + K + cols, cols < K, 0.).to(tl.float32)
        x = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(X + start + cols, cols < K, 0.).to(tl.float32)
    peak = tl.max(tl.abs(x), 0)
    if EXPERT:
        # CT rounds twice in BF16 and uses the entire signed byte range.
        step = tl.div_rn(peak, 127.5).to(tl.bfloat16).to(tl.float32)
        step = tl.where(step == 0, 0.0078125, step)
        codes = tl.div_rn(x, step).to(tl.bfloat16).to(tl.float32)
        codes = tl.maximum(-128., tl.minimum(127., codes))
    else:
        step = tl.maximum(tl.div_rn(peak, 127.), 1.e-12)
        codes = tl.maximum(-127., tl.minimum(127., tl.div_rn(x, step)))
    tl.store(Q + start + cols, libdevice.rint(codes).to(tl.int8), cols < K)
    tl.store(S + row, step)


def quant(x, *, swiglu=False, counts=None):
    k = x.size(-1) // (2 if swiglu else 1)
    q = torch.empty((*x.shape[:-1], k), device=x.device, dtype=torch.int8)
    scale = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
    _quant[(scale.numel(),)](x.contiguous(), q, scale, counts, x.size(-2), k,
                             triton.next_power_of_2(k), swiglu, counts is not None,
                             num_warps=4, enable_fp_fusion=False)
    return q, scale


@cache
def plan(device, m, k):
    result = _solution(device, m, k)
    if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        print(f"GLM54 W8A8 M={m} N=6144 K={k} hipBLASLt={result}", flush=True)
    return result


def project(x, pair, *, swiglu=False):
    w, s = pair
    q, scale = quant(x, swiglu=swiglu)
    m, k = q.shape
    # Use the checked zero-workspace plan from #760. Its MiniMax-specific
    # Triton fallback cannot handle GLM's K=16384 and K=2048.
    if w.shape == (6144, k) and plan(q.device, m, k) is not None:
        return native_mm(q, w.t(), scale, s.flatten())
    padded = max(32, triton.cdiv(m, 16) * 16)
    if padded != m:
        q = F.pad(q, (0, 0, 0, padded - m))
    return (torch._int_mm(q, w.t())[:m].float() * scale[:, None] * s.t()).bfloat16()


@triton.jit
def _pack(X, EXPERT, ROWS, COUNTS, PACKED, M, H: tl.constexpr):
    pair = tl.program_id(0)
    e = tl.load(EXPERT + pair)
    if (e >= 0) & (e < 32):
        row = tl.atomic_add(COUNTS + e, 1)
        tl.store(ROWS + pair, row)
        col = tl.arange(0, 8192)
        x = tl.load(X + (pair // 8) * H + col, col < H, 0)
        tl.store(PACKED + (e * M + row) * H + col, x, col < H)


@triton.jit
def _combine(Y, EXPERT, ROWS, WEIGHTS, OUT, M, H: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0., tl.float32)
    for j in tl.static_range(8):
        p = token * 8 + j
        e = tl.load(EXPERT + p)
        valid = (e >= 0) & (e < 32)
        row = tl.load(ROWS + p, valid, 0)
        val = tl.load(Y + (e * M + row) * H + col, valid, 0.)
        acc += val.to(tl.float32) * tl.load(WEIGHTS + p)
    tl.store(OUT + token * H + col, acc)


def experts(x, ids, weights, packed, rank):
    """One dispatch, two masked integer GEMMs and a local weighted combine.

    An expert can receive every token. Allocate that upper bound but only
    touch the rows returned by atomic reservation. Top-k ids are distinct.
    """
    m, h = x.shape
    if h != 6144 or ids.shape != (m, 8) or weights.shape != ids.shape:
        raise ValueError("unexpected GLM54 expert input")
    local = (ids - rank * 32).int().contiguous()
    counts = x.new_zeros(32, dtype=torch.int32)
    rows = torch.empty_like(local)
    buf = x.new_empty(32, m, h)
    _pack[(8 * m,)](x.contiguous(), local, rows, counts, buf, m, h)
    w13, w2, s13, s2 = packed
    codes, scales = quant(buf, counts=counts)
    gate_up = masked_mm(codes, scales, w13, s13, counts)
    codes, scales = quant(gate_up, swiglu=True, counts=counts)
    del gate_up
    y = masked_mm(codes, scales, w2, s2, counts)
    out = x.new_empty((m, h), dtype=torch.float32)
    _combine[(m, h // 256)](y, local, rows, weights.contiguous(), out, m, h,
                            enable_fp_fusion=False)
    return out
