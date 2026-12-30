# SPDX-License-Identifier: Apache-2.0
"""Reduce a greedy DFly vocabulary in parallel before exchanging candidates."""
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _winner(values, valid):
    # torch.argmax returns the first NaN if there is one, otherwise the
    # first maximum. Retain that ordering within and between partitions.
    nan = ((values.to(tl.uint32, bitcast=True) & 0x7fffffff) > 0x7f800000) & valid
    has_nan = tl.max(nan.to(tl.int32), 0) != 0
    best = tl.max(tl.where(valid & ~nan, values, -float("inf")), 0)
    hits = tl.where(has_nan, nan, valid & (values == best))
    return tl.where(has_nan, float("nan"), best), hits


@triton.jit
def _tile_max(X, Out, Width, Stride, Tiles, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    live = col < Width
    vals = tl.load(X + row * Stride + col, live, -float("inf")).to(tl.float32)
    score, hits = _winner(vals, live)
    # A tile-relative offset is exact in the FP32 pair.
    index = tl.min(tl.where(hits, col, 0x7fffffff), 0) - tile * BLOCK
    out = Out + (row * Tiles + tile) * 2
    tl.store(out, score)
    tl.store(out + 1, index)


@triton.jit
def _select_id(Pairs, Output, Rows, Width, Tiles: tl.constexpr,
               Ranks: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    rank = i // Tiles
    live = rank < Ranks
    offset = ((rank * Rows + row) * Tiles + (i % Tiles)) * 2
    scores = tl.load(Pairs + offset, live, -float("inf"))
    _, hits = _winner(scores, live)
    local = tl.load(Pairs + offset + 1, live, 0).to(tl.int32)
    # Pairs arrive in TP rank order. The lowest winning pair and its
    # lowest local offset yield the first maximum in vocabulary order.
    winner = tl.min(tl.where(hits, i, 0x7fffffff), 0)
    within = tl.sum(tl.where(i == winner, local, 0), 0)
    token = (winner // Tiles).to(tl.int64) * Width + (winner % Tiles) * TILE + within
    tl.store(Output + row, token)


def greedy_ids(logits, gather):
    """Reduce corrected logits from equal, unpadded vocabulary partitions."""
    rows, width = logits.shape
    block = 4096
    tiles = triton.cdiv(width, block)
    partial = torch.empty((rows, tiles * 2), device=logits.device, dtype=torch.float32)
    _tile_max[(tiles, rows)](
        logits, partial, width, logits.stride(0), tiles, block, num_warps=4,
    )
    pairs = gather(partial, dim=0)
    ranks = pairs.shape[0] // rows
    out = torch.empty(rows, device=logits.device, dtype=torch.long)
    _select_id[(rows,)](
        pairs, out, rows, width, tiles, ranks, block, triton.next_power_of_2(ranks * tiles),
        num_warps=1,
    )
    return out
