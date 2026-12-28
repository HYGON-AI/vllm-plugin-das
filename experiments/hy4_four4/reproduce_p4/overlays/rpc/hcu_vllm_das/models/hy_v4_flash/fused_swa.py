# SPDX-License-Identifier: Apache-2.0
"""Produce the PCP window layer's logical top-k rows on its current stream."""

import torch
from vllm.triton_utils import tl, triton


_COUNTS = ("num_segments", "num_actual_tokens")


@triton.jit(
    do_not_specialize=_COUNTS,
    do_not_specialize_on_alignment=_COUNTS,
)
def _fill_window_indices(
    output, starts, seq_lens, num_segments, num_actual_tokens,
    WINDOW: tl.constexpr, WIDTH: tl.constexpr,
    origins=None, HAS_ORIGINS: tl.constexpr = False,
):
    row = tl.program_id(0)
    # searchsorted(starts[1:], row, right=True) also skips empty segments.
    # Typical PCP16 batches fit in one wave. Keep the tile size independent
    # of the number of requests, including when a larger batch needs more.
    request = 0
    for base in range(0, num_segments, 64):
        segment = base + tl.arange(0, 64)
        end = tl.load(starts + segment + 1, segment < num_segments, 0)
        completed = (segment < num_segments) & (end <= row)
        request += tl.sum(completed.to(tl.int32), 0)

    # For monotone offsets, request == num_segments iff row >= starts[-1].
    live = (request < num_segments) & (row < num_actual_tokens)
    end = tl.load(starts + request + 1, live, 0)
    length = tl.load(seq_lens + request, live, 0)
    # seq_len - (end - start) + row - start includes any cached prefix.
    logical = length - end + row
    column = tl.arange(0, WIDTH)
    index = logical - WINDOW + 1 + column
    valid = live & (logical >= 0) & (column < WINDOW) & (index >= 0)
    if HAS_ORIGINS:
        origin = tl.load(origins + request, live, 0)
        index -= origin
    tl.store(output + row * WIDTH + column, tl.where(valid, index, -1))


def try_fill_window_indices(output, starts, seq_lens, num_actual_tokens, window, *, origins=None):
    """Return False before writing anything if the metadata layout differs."""
    if (window != 512 or output.ndim != 2 or output.shape[1] != 2048
            or output.dtype != torch.int32 or not output.is_contiguous()
            or starts.ndim != 1 or seq_lens.ndim != 1
            or starts.device != output.device or seq_lens.device != output.device
            or starts.dtype != torch.int32 or seq_lens.dtype != torch.int32
            or not starts.is_contiguous() or not seq_lens.is_contiguous()
            or starts.numel() < 2 or seq_lens.numel() < starts.numel() - 1):
        return False
    if origins is not None and (origins.shape != (starts.numel() - 1,)
            or origins.device != output.device or origins.dtype != torch.int32
            or not origins.is_contiguous()):
        return False
    if output.shape[0]:
        _fill_window_indices[(output.shape[0],)](
            output, starts, seq_lens, starts.numel() - 1, num_actual_tokens,
            WINDOW=window, WIDTH=output.shape[1],
            origins=origins, HAS_ORIGINS=origins is not None,
        )
    return True
