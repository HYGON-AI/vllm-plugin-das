# SPDX-License-Identifier: Apache-2.0
"""Fuse the existing BF16 interleaved rotation, FWHT, and paged key placement."""

import torch
import triton
import triton.language as tl

from .indexpool_triton import _fwht_round


@triton.jit
def _phase(P, F, A, AXIS: tl.constexpr, TOKEN: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, 32)
    # Interleaved (12,10,10). Coordinates 30 and 31 come from the first plane.
    plane = tl.where(k < 30, k % 3, 0)
    position = tl.load(P + plane * AXIS + r * TOKEN)
    tl.store(A + r * 32 + k, position.to(tl.float32) * tl.load(F + k))


def trig(positions, inverse):
    angles = torch.empty(
        (positions.shape[-1], 32), device=positions.device, dtype=torch.float32
    )
    _phase[(angles.shape[0],)](
        positions,
        inverse,
        angles,
        positions.stride(0) if positions.ndim == 2 else 0,
        positions.stride(-1),
        num_warps=1,
        enable_fp_fusion=False,
    )
    # Use the same sin/cos kernels as the reference implementation even for padded positions.
    return angles.cos(), angles.sin()


@triton.jit
def _transform(
    X,
    C,
    S,
    OUT,
    SC,
    TABLE,
    OWNER,
    GROUP,
    LIVE,
    HEADS: tl.constexpr,
    WRITE: tl.constexpr,
    ROW: tl.constexpr,
    PAGE: tl.constexpr,
    NCOLS: tl.constexpr,
):
    t = tl.program_id(0)
    i = tl.arange(0, 128)
    p = t // HEADS
    k = i % 32
    even = tl.load(X + t * 128 + 64 + 2 * k).to(tl.float32)
    odd = tl.load(X + t * 128 + 65 + 2 * k).to(tl.float32)
    a = tl.where(i < 96, even, odd)
    b = tl.where(i < 96, -odd, even)
    # Reproduce the BF16 materialization before the seven butterfly rounds.
    rot = a * tl.load(C + p * 32 + k) + b * tl.load(S + p * 32 + k)
    # Keep BF16 round-to-nearest-even explicit. Some interpreter builds
    # truncate the low bits on a direct BF16 cast.
    bits = rot.to(tl.uint32, bitcast=True)
    rounded = ((bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000).to(tl.uint32)
    real = tl.where(rot != rot, rot, rounded.to(tl.float32, bitcast=True))  # noqa: PLR0124
    x = tl.where(i < 64, tl.load(X + t * 128 + i).to(tl.float32), real)
    for j in tl.static_range(7):
        x = _fwht_round(x, 1 << j)
    x = x * (128.0**-0.5)
    peak = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-4)
    scale = tl.exp2(tl.ceil(tl.log2(tl.div_rn(peak, 448.0))))
    scale = tl.where(tl.sum((x != x).to(tl.int32), 0) > 0, float("nan"), scale)  # noqa: PLR0124
    y = tl.div_rn(x, scale)
    fp = tl.where(y != y, float("nan"), tl.maximum(-448.0, tl.minimum(y, 448.0)))  # noqa: PLR0124
    if WRITE:
        if tl.load(LIVE + p):
            owner = tl.load(OWNER + p).to(tl.int64)
            g = tl.load(GROUP + p).to(tl.int64)
            col = tl.minimum(tl.maximum(g // 64, 0), NCOLS - 1)
            page = tl.load(TABLE + owner * ROW + col).to(tl.int64)
            slot = g & 63
            # The physical page contains 8192 payload bytes followed by 64 FP32 scales.
            base = page * PAGE
            tl.store(OUT + base + slot * 128 + i, fp)
            tl.store(SC + base // 4 + 2048 + slot, scale)
    else:
        tl.store(OUT + t * 128 + i, fp)
        tl.store(SC + t, scale)


def query(x, angles):
    n = x.shape[0] * 16
    q = torch.empty((n, 128), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n,), device=x.device, dtype=torch.float32)
    _transform[(n,)](
        x,
        *angles,
        q,
        scale,
        None,
        None,
        None,
        None,
        16,
        False,
        0,
        0,
        0,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q, scale


def keys(x, angles, cache, table, owner, group, live):
    _transform[(x.shape[0],)](
        x,
        *angles,
        cache.view(torch.float8_e4m3fn),
        cache.view(torch.float32),
        table,
        owner,
        group,
        live,
        1,
        True,
        table.stride(0),
        cache.stride(0),
        table.shape[1],
        num_warps=1,
        enable_fp_fusion=False,
    )
