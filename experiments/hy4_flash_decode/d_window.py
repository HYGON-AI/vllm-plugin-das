# SPDX-License-Identifier: Apache-2.0
"""One launch for the logical SWA indices in short decode graphs."""

import logging

import torch
import triton
import triton.language as tl

_seen = set()


@triton.jit
def _window(
    START,
    LENGTH,
    OUT,
    ACTUAL,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.arange(0, BLOCK)
    ends = tl.load(START + 1 + request, request < N, other=2147483647)
    # Right insertion over end offsets. Ignore repeated empty intervals.
    index = tl.minimum(tl.sum((ends <= row).to(tl.int32), 0), N - 1)
    end = tl.load(START + index + 1)
    logical = tl.load(LENGTH + index) + row - end
    live = (row < ACTUAL) & (row < tl.load(START + N)) & (logical >= 0)
    cols = tl.arange(0, 512)
    keys = logical - 511 + cols
    dest = OUT + row * STRIDE + cols
    tl.store(dest, tl.where(live & (keys >= 0), keys, -1))
    for block in tl.static_range(1, WIDTH // 512):
        tl.store(dest + block * 512, tl.full([512], -1, tl.int32))


def try_window(output, window, meta):
    if (
        window != 512
        or output.ndim != 2
        or not 0 < output.shape[0] <= 128
        or output.shape[1] not in (512, 2048)
        or not output.is_cuda
        or output.dtype != torch.int32
        or output.stride(1) != 1
        or output.stride(0) < output.shape[1]
    ):
        return False
    starts, lengths, actual = (
        meta.query_start_loc,
        meta.seq_lens,
        meta.num_actual_tokens,
    )
    n = starts.numel() - 1
    if (
        not isinstance(actual, int)
        or not 1 <= n <= 128
        or lengths.numel() < n
        or any(
            x.device != output.device
            or x.dtype != torch.int32
            or x.ndim != 1
            or not x.is_contiguous()
            for x in (starts, lengths)
        )
    ):
        return False
    _window[(output.shape[0],)](
        starts,
        lengths,
        output,
        actual,
        n,
        triton.next_power_of_2(n),
        output.stride(0),
        output.shape[1],
        num_warps=2,
    )
    capture = torch.cuda.is_current_stream_capturing()
    if capture not in _seen:
        _seen.add(capture)
        logging.getLogger("vllm").info(
            "Fused HY4 SWA window rows=%d width=%d requests=%d capture=%s",
            *output.shape,
            n,
            capture,
        )
    return True
