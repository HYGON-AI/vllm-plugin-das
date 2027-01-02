# SPDX-License-Identifier: Apache-2.0
"""Rebuild causal SWA rows on the device in one graph-replayable launch."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["Actual", "Requests", "PITCH"])
def _write_window(STARTS, LENGTHS, OUT, Actual, Requests, PITCH,
                  WINDOW: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = (row < Actual) & (row < tl.load(STARTS + Requests))
    if (tl.program_id(1) * BLOCK < WINDOW) & live:
        # searchsorted(starts[1:], row, right=True), including empty requests.
        low = 0
        high = Requests
        while low < high:
            mid = (low + high) // 2
            right = tl.load(STARTS + mid + 1) <= row
            low = tl.where(right, mid + 1, low)
            high = tl.where(right, high, mid)
        owner = tl.minimum(low, Requests - 1)
        end = tl.load(LENGTHS + owner) - tl.load(STARTS + owner + 1) + row
        logical = tl.maximum(end + 1 - WINDOW + col, -1)
        value = tl.where(col < WINDOW, logical, -1)
    else:
        value = tl.full((BLOCK,), -1, tl.int32)
    tl.store(OUT + row.to(tl.int64) * PITCH + col, value, mask=col < WIDTH)


_PRECOMPILED_KEYS: set[tuple[int, int, int]] = set()


def precompile_write_window(output: torch.Tensor, window: int) -> None:
    """Warm/compile ``_write_window`` outside stream capture for ``(window, width)``."""
    if (
        output.ndim != 2
        or not output.is_cuda
        or output.dtype != torch.int32
        or not 0 < window <= output.shape[1]
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    width = int(output.shape[1])
    dev_idx = output.device.index if output.device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(window), width)
    if key in _PRECOMPILED_KEYS:
        return
    block = min(triton.next_power_of_2(width), 512)
    dummy_starts = torch.tensor([0, 1], dtype=torch.int32, device=output.device)
    dummy_lens = torch.tensor([1], dtype=torch.int32, device=output.device)
    dummy_out = torch.empty((1, width), dtype=torch.int32, device=output.device)
    _write_window[(1, triton.cdiv(width, block))](
        dummy_starts, dummy_lens, dummy_out, 1, 1,
        dummy_out.stride(0), window, width, block, num_warps=4,
    )
    _PRECOMPILED_KEYS.add(key)


def write_window(output, meta, window):
    starts, lengths = meta.query_start_loc, meta.seq_lens
    requests = starts.numel() - 1
    if (output.ndim != 2 or not output.is_cuda or output.stride(1) != 1
            or output.dtype != torch.int32 or output.stride(0) < output.shape[1]
            or not 0 < window <= output.shape[1] or requests <= 0
            or lengths.numel() < requests or any(
                t.device != output.device or t.dtype != torch.int32
                or t.ndim != 1 or not t.is_contiguous() for t in (starts, lengths))):
        return False
    rows, width = output.shape
    if rows:
        block = min(triton.next_power_of_2(width), 512)
        _write_window[(rows, triton.cdiv(width, block))](
            starts, lengths, output, meta.num_actual_tokens, requests,
            output.stride(0), window, width, block, num_warps=4,
        )
    return True
