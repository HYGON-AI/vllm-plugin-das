# SPDX-License-Identifier: Apache-2.0
"""Deterministic expansion of native QSA top-k results on AMD.

Native top-k may permute its output and choose different groups tied at the
cutoff. Use its cutoff score, retain every strictly higher score, then fill
remaining slots with tied groups in ascending logical group order. A prefix
scan emits the selected groups in that same order, including the causal tail.
Scores are compared exactly; no epsilon or score perturbation is introduced.
"""

import os
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_requests"])
def _repair_expand_kernel(
    scores,
    visible_counts,
    selected_groups,
    positions,
    lengths,
    requests,
    output,
    score_stride: tl.constexpr,
    group_stride: tl.constexpr,
    output_stride: tl.constexpr,
    columns: tl.constexpr,
    block_size: tl.constexpr,
    num_requests,
):
    row = tl.program_id(0)
    group_id = tl.arange(0, block_size)
    selected_rank = tl.arange(0, 512)
    visible = tl.minimum(tl.load(visible_counts + row), columns)
    selected_count = tl.minimum(visible, 512)
    groups = tl.load(
        selected_groups + row * group_stride + selected_rank,
        selected_rank < selected_count,
        other=0,
    )
    selected_scores = tl.load(
        scores + row * score_stride + groups,
        (selected_rank < selected_count) & (groups >= 0) & (groups < visible),
        other=float("inf"),
    )
    cutoff = tl.min(selected_scores, 0)
    score = tl.load(
        scores + row * score_stride + group_id,
        group_id < visible,
        other=-float("inf"),
    )
    above = (group_id < visible) & (score > cutoff)
    tied = (group_id < visible) & (score == cutoff)
    ties_needed = 512 - tl.sum(above.to(tl.int32), 0)
    tie_rank = tl.cumsum(tied.to(tl.int32), 0)
    keep = (group_id < visible) & (
        (visible <= 512) | above | (tied & (tie_rank <= ties_needed))
    )
    output_rank = tl.cumsum(keep.to(tl.int32), 0) - 1

    position = tl.load(positions + row)
    request = tl.load(requests + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    length = tl.load(
        lengths + safe_request,
        (request >= 0) & (request < num_requests),
        other=0,
    )
    offset = tl.arange(0, 4)
    token = group_id[:, None] * 4 + offset[None, :]
    tl.store(
        output + row * output_stride + output_rank[:, None] * 4 + offset[None, :],
        tl.where(token < length, token, -1),
        keep[:, None],
    )

    # These stores cover only slots after the selected complete groups, so
    # they never overlap the scattered expansion stores above.
    expanded_count = selected_count * 4
    tail_start = ((position + 1) // 4) * 4
    tail_count = position + 1 - tail_start
    slot = tl.arange(0, 4096)
    tail_offset = slot - expanded_count
    is_tail = (tail_offset >= 0) & (tail_offset < tail_count) & (tail_offset < 3)
    tail = tail_start + tail_offset
    tl.store(
        output + row * output_stride + slot,
        tl.where(is_tail & (tail >= 0) & (tail < length), tail, -1),
        (slot >= expanded_count) & (slot < 2051),
    )


@triton.jit(do_not_specialize=["num_requests"])
def _packed_repair_expand_kernel(
    scores,
    visible_counts,
    selected_groups,
    positions,
    lengths,
    requests,
    output,
    score_stride: tl.constexpr,
    group_stride: tl.constexpr,
    output_stride: tl.constexpr,
    columns: tl.constexpr,
    block_size: tl.constexpr,
    num_requests,
):
    row = tl.program_id(0)
    group_id = tl.arange(0, block_size)
    selected_rank = tl.arange(0, 512)
    visible = tl.minimum(tl.load(visible_counts + row), columns)
    selected_count = tl.minimum(visible, 512)
    if visible <= 512:
        keep = group_id < visible
        output_rank = group_id
    else:
        groups = tl.load(
            selected_groups + row * group_stride + selected_rank,
            selected_rank < selected_count, other=0,
        )
        selected_scores = tl.load(
            scores + row * score_stride + groups,
            (selected_rank < selected_count) & (groups >= 0) & (groups < visible),
            other=float("inf"),
        )
        cutoff = tl.min(selected_scores, 0)
        score = tl.load(scores + row * score_stride + group_id,
                        group_id < visible, other=-float("inf"))
        above = (group_id < visible) & (score > cutoff)
        tied = (group_id < visible) & (score == cutoff)
        ties_needed = 512 - tl.sum(above.to(tl.int32), 0)
        # One exact integer scan carries both prefix counts. The radix is
        # larger than the total number of ties, so lower digits cannot carry.
        # Valid native top-k implies at most511 strictly higher scores.
        RADIX: tl.constexpr = 2 * block_size
        packed = above.to(tl.int32) * RADIX + tied.to(tl.int32)
        prefix = tl.cumsum(packed, 0)
        above_rank = prefix // RADIX
        tie_rank = prefix % RADIX
        keep = (group_id < visible) & (above | (tied & (tie_rank <= ties_needed)))
        output_rank = above_rank + tl.minimum(tie_rank, tl.maximum(ties_needed, 0)) - 1


    position = tl.load(positions + row)
    request = tl.load(requests + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    length = tl.load(
        lengths + safe_request,
        (request >= 0) & (request < num_requests),
        other=0,
    )
    offset = tl.arange(0, 4)
    token = group_id[:, None] * 4 + offset[None, :]
    tl.store(
        output + row * output_stride + output_rank[:, None] * 4 + offset[None, :],
        tl.where(token < length, token, -1),
        keep[:, None],
    )

    # These stores cover only slots after the selected complete groups, so
    # they never overlap the scattered expansion stores above.
    expanded_count = selected_count * 4
    tail_start = ((position + 1) // 4) * 4
    tail_count = position + 1 - tail_start
    slot = tl.arange(0, 4096)
    tail_offset = slot - expanded_count
    is_tail = (tail_offset >= 0) & (tail_offset < tail_count) & (tail_offset < 3)
    tail = tail_start + tail_offset
    tl.store(
        output + row * output_stride + slot,
        tl.where(is_tail & (tail >= 0) & (tail < length), tail, -1),
        (slot >= expanded_count) & (slot < 2051),
    )

@triton.jit
def _repair_tile_counts_kernel(
    scores, visible_counts, selected_groups, counts,
    score_stride: tl.constexpr, group_stride: tl.constexpr,
    columns: tl.constexpr, tiles: tl.constexpr, tile_size: tl.constexpr,
):
    """Bound compiler IR size independently of the maximum context length."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    visible = tl.minimum(tl.load(visible_counts + row), columns)
    rank = tl.arange(0, 512)
    groups = tl.load(selected_groups + row * group_stride + rank,
                     rank < tl.minimum(visible, 512), other=0)
    selected_scores = tl.load(
        scores + row * score_stride + groups,
        (rank < tl.minimum(visible, 512)) & (groups >= 0) & (groups < visible),
        other=float("inf"),
    )
    cutoff = tl.min(selected_scores, 0)
    group = tile * tile_size + tl.arange(0, tile_size)
    score = tl.load(scores + row * score_stride + group,
                    group < visible, other=-float("inf"))
    above = (group < visible) & (score > cutoff)
    tied = (group < visible) & (score == cutoff)
    base = counts + (row * tiles + tile) * 2
    tl.store(base, tl.sum(above.to(tl.int32), 0))
    tl.store(base + 1, tl.sum(tied.to(tl.int32), 0))


@triton.jit(do_not_specialize=["num_requests"])
def _repair_tile_expand_kernel(
    scores, visible_counts, selected_groups, positions, lengths, requests,
    counts, output, score_stride: tl.constexpr, group_stride: tl.constexpr,
    output_stride: tl.constexpr, columns: tl.constexpr,
    tiles: tl.constexpr, tile_size: tl.constexpr, count_size: tl.constexpr,
    num_requests,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    visible = tl.minimum(tl.load(visible_counts + row), columns)
    selected_count = tl.minimum(visible, 512)
    group = tile * tile_size + tl.arange(0, tile_size)
    if visible <= 512:
        keep = group < visible
        output_rank = group
    else:
        rank = tl.arange(0, 512)
        groups = tl.load(selected_groups + row * group_stride + rank)
        selected_scores = tl.load(
            scores + row * score_stride + groups,
            (groups >= 0) & (groups < visible), other=float("inf"),
        )
        cutoff = tl.min(selected_scores, 0)
        index = tl.arange(0, count_size)
        above_counts = tl.load(counts + (row * tiles + index) * 2,
                               index < tiles, other=0)
        tie_counts = tl.load(counts + (row * tiles + index) * 2 + 1,
                             index < tiles, other=0)
        ties_needed = 512 - tl.sum(above_counts, 0)
        above_before = tl.sum(tl.where(index < tile, above_counts, 0), 0)
        ties_before = tl.sum(tl.where(index < tile, tie_counts, 0), 0)
        score = tl.load(scores + row * score_stride + group,
                        group < visible, other=-float("inf"))
        above = (group < visible) & (score > cutoff)
        tied = (group < visible) & (score == cutoff)
        # Local integer scan; no carry from the tie digit is possible.
        radix: tl.constexpr = 2 * tile_size
        prefix = tl.cumsum(above.to(tl.int32) * radix + tied.to(tl.int32), 0)
        above_rank = above_before + prefix // radix
        tie_rank = ties_before + prefix % radix
        keep = (group < visible) & (above | (tied & (tie_rank <= ties_needed)))
        output_rank = above_rank + tl.minimum(tie_rank, tl.maximum(ties_needed, 0)) - 1

    request = tl.load(requests + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    length = tl.load(lengths + safe_request,
                     (request >= 0) & (request < num_requests), other=0)
    offset = tl.arange(0, 4)
    token = group[:, None] * 4 + offset[None, :]
    tl.store(output + row * output_stride + output_rank[:, None] * 4 + offset[None, :],
             tl.where(token < length, token, -1), keep[:, None])
    if tile == 0:
        position = tl.load(positions + row)
        expanded_count = selected_count * 4
        tail_start = ((position + 1) // 4) * 4
        tail_count = position + 1 - tail_start
        slot = tl.arange(0, 4096)
        tail_offset = slot - expanded_count
        is_tail = (tail_offset >= 0) & (tail_offset < tail_count) & (tail_offset < 3)
        tail = tail_start + tail_offset
        tl.store(output + row * output_stride + slot,
                 tl.where(is_tail & (tail >= 0) & (tail < length), tail, -1),
                 (slot >= expanded_count) & (slot < 2051))


def repair_expand(logits, visible, blocks, positions, lengths, requests, out=None):
    """Expand exact native top-k scores with stable ties and group ordering.

    The caller supplies valid native top-k group IDs in the first
    min(visible, 512) slots. Only the 4:1 / 2048-token QSA layout is supported.
    This function performs no host synchronization and supports graph capture.
    """
    rows, columns = logits.shape
    assert columns > 0 and logits.is_cuda and logits.dtype == torch.float32
    assert logits.stride(1) == 1
    assert blocks.shape == (rows, 512) and blocks.dtype == torch.int32
    assert blocks.stride(1) == 1
    assert visible.shape == positions.shape == requests.shape == (rows,)
    assert visible.stride(0) == positions.stride(0) == requests.stride(0) == 1
    assert lengths.ndim == 1 and lengths.numel() > 0 and lengths.stride(0) == 1
    assert all(
        t.device == logits.device
        for t in (visible, blocks, positions, lengths, requests)
    )
    if out is None:
        out = torch.empty((rows, 2051), device=logits.device, dtype=torch.int32)
    assert out.shape == (rows, 2051) and out.dtype == torch.int32
    assert out.device == logits.device and out.stride(1) == 1
    if rows:
        if columns > 32768:
            # Avoid a 65536-lane scan and [65536, 4] scatter at 128K context.
            # Device scratch allocation is graph-capture safe; no host readback.
            tile_size = 1024
            tiles = triton.cdiv(columns, tile_size)
            counts = torch.empty((rows, tiles, 2), device=logits.device,
                                 dtype=torch.int32)
            _repair_tile_counts_kernel[(rows, tiles)](
                logits, visible, blocks, counts, logits.stride(0), blocks.stride(0),
                columns, tiles, tile_size, num_warps=4,
            )
            _repair_tile_expand_kernel[(rows, tiles)](
                logits, visible, blocks, positions, lengths, requests, counts, out,
                logits.stride(0), blocks.stride(0), out.stride(0), columns, tiles,
                tile_size, triton.next_power_of_2(tiles), lengths.numel(), num_warps=4,
            )
            return out
        packed = os.getenv('HCU_QWEN4_QSA_PACKED_SCAN', '0') == '1' and columns <= 32768
        kernel = _packed_repair_expand_kernel if packed else _repair_expand_kernel
        kernel[(rows,)](
            logits,
            visible,
            blocks,
            positions,
            lengths,
            requests,
            out,
            logits.stride(0),
            blocks.stride(0),
            out.stride(0),
            columns,
            triton.next_power_of_2(columns),
            lengths.numel(),
            num_warps=8 if packed else 4,
        )
    return out
