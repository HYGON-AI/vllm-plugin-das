# SPDX-License-Identifier: Apache-2.0
"""Greedy draft token selection. Only a fully sharded, unpadded TP4 head is eligible."""

import torch
import triton
import triton.language as tl


@triton.jit
def _candidates(
    X, Pairs, Offset, N: tl.constexpr, NT: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, mask=col < N, other=0.0)
    # Signed FP32 order. torch.argmax gives NaN precedence and breaks ties
    # (including -0/+0 and NaN payloads) by the lowest global token ID.
    raw = x.to(tl.int32, bitcast=True)
    ab = raw & 0x7FFFFFFF
    bits = tl.where(raw < 0, raw ^ 0x7FFFFFFF, raw)
    key = tl.where(ab == 0, 0, tl.where(ab > 0x7F800000, 0x7FFFFFFF, bits))
    key = tl.where(col < N, key, -2147483647)
    best = tl.max(key, 0)
    token = tl.min(tl.where(key == best, col, 0x7FFFFFFF), 0)
    base = (row * NT + tile) * 2
    tl.store(Pairs + base, best)
    tl.store(Pairs + base + 1, token + Offset)


@triton.jit
def _rows(
    Pairs,
    Out,
    M: tl.constexpr,
    NT: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    PACK: tl.constexpr,
):
    row = tl.program_id(0)
    x = tl.arange(0, BLOCK)
    inds = ((x // NT) * M + row) * NT + x % NT
    mask = x < RANKS * NT
    key = tl.load(Pairs + 2 * inds, mask=mask, other=-2147483647)
    idx = tl.load(Pairs + 2 * inds + 1, mask=mask, other=0x7FFFFFFF)
    best = tl.max(key, 0)
    token = tl.min(tl.where(key == best, idx, 0x7FFFFFFF), 0)
    if PACK:
        tl.store(Out + 2 * row, best)
        tl.store(Out + 2 * row + 1, token)
    else:
        tl.store(Out + row, token.to(tl.int64))


def tile_max(x, offset, gather, block=1024, pack=False, warps=2):
    """gather concatenates [rows, tiles, 2] along dimension zero, in TP rank order."""
    if (
        x.ndim != 2
        or x.dtype != torch.float32
        or x.shape[1] != 30208
        or not 1 <= x.shape[0] <= 64
        or not x.is_contiguous()
        or not x.is_cuda
        or offset not in (0, 30208, 60416, 90624)
    ):
        raise ValueError(
            "Need a complete contiguous partition of the shared FP32 draft head"
        )
    rows, n = x.shape
    tiles = triton.cdiv(n, block)
    pairs = torch.empty((rows, tiles, 2), dtype=torch.int32, device=x.device)
    _candidates[(rows, tiles)](x, pairs, offset, n, tiles, block, num_warps=warps)
    if pack:
        compact = torch.empty((rows, 1, 2), dtype=torch.int32, device=x.device)
        _rows[(rows,)](
            pairs,
            compact,
            rows,
            tiles,
            1,
            triton.next_power_of_2(tiles),
            True,
            num_warps=1,
        )
        pairs = compact
        tiles = 1
    gathered = gather(pairs, dim=0).contiguous()
    if gathered.shape != (rows * 4, tiles, 2) or gathered.dtype != torch.int32:
        raise RuntimeError("Unexpected TP group size or layout")
    out = torch.empty((rows,), dtype=torch.int64, device=x.device)
    _rows[(rows,)](
        gathered,
        out,
        rows,
        tiles,
        4,
        triton.next_power_of_2(tiles * 4),
        False,
        num_warps=1,
    )
    return out
