# SPDX-License-Identifier: Apache-2.0
"""HY4 Flash SWA rows: keep the Plugin's left padding within the 512-token window."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['nreq', 'num_tokens'])
def _write_window_rows(dst, lengths, offsets, nreq, num_tokens,
                       WINDOW: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    # Equivalent to searchsorted(offsets[1:], row, right=True), including
    # repeated boundaries for empty requests; cap invalid rows before loading.
    req = tl.arange(0, 128)
    ends = tl.load(offsets + 1 + req, req < nreq, other=2147483647)
    owner = tl.minimum(tl.sum((ends <= row).to(tl.int32), 0), nreq - 1)
    end = tl.load(offsets + owner + 1)
    position = tl.load(lengths + owner).to(tl.int64) + (row - end)
    active = (row < num_tokens) & (row < tl.load(offsets + nreq))
    col = tl.arange(0, WIDTH)
    index = position + col - (WINDOW - 1)
    keep = active & (col < WINDOW) & (index >= 0)
    tl.store(dst + row * WIDTH + col, tl.where(keep, index, -1).to(tl.int32))


def write_window_rows(output, lengths, starts, num_tokens):
    _write_window_rows[(output.shape[0],)](
        output, lengths, starts, starts.numel() - 1, num_tokens,
        WINDOW=512, WIDTH=2048, num_warps=4,
    )
