# SPDX-License-Identifier: Apache-2.0
"""Pack overlapping causal windows once per query segment for FlashMLA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_segments(Logical, Owners, Table, Compact, Slots,
                   ROW_STRIDE, TABLE_STRIDE, TABLE_COLS, N_REQ, CAPACITY,
                   PHYSICAL_STRIDE, BLOCK_SIZE: tl.constexpr, WINDOW: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WINDOW)
    owner = tl.load(Owners + row)
    prev = tl.load(Owners + row - 1, row > 0, -1)
    key = tl.load(Logical + row * ROW_STRIDE + col)
    good_owner = (owner >= 0) & (owner < N_REQ)
    page = tl.maximum(key, 0) // BLOCK_SIZE
    live = good_owner & (key >= 0) & (page < TABLE_COLS)
    block = tl.load(Table + owner.to(tl.int64) * TABLE_STRIDE + page, live, -1)
    slot = block.to(tl.int64) * PHYSICAL_STRIDE + key % BLOCK_SIZE
    valid = live & (block >= 0) & (slot < CAPACITY)
    # FlashWindowIndexer advances by one token inside each query segment.
    # Preserve the first window and append only the new boundary row. Two
    # PCP chunks of one prompt are still independent query segments.
    dest = row + owner * (WINDOW - 1) + col
    tl.store(Compact + row * WINDOW + col, tl.where(valid, dest, -1))
    write = good_owner & ((prev != owner) | (col == WINDOW - 1))
    tl.store(Slots + dest, tl.where(valid, slot, -1).to(tl.int32), write)


@triton.jit
def _unpack_fp8(Values, Scales, Rope, Slots, Out):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    # Skip unused halos of early queries and zero-length segments.
    if slot >= 0:
        i = tl.arange(0, 512)
        j = tl.arange(0, 64)
        value = tl.load(Values + slot * 656 + i)
        scale = tl.load(Scales + slot * 164 + 128 + i // 128)
        pe = tl.load(Rope + slot * 328 + 264 + j)
        tl.store(Out + row * 576 + i, value.to(tl.float32) * scale)
        tl.store(Out + row * 576 + 512 + j, pe)


def pack_windows(pages, logical, owners, table, num_segments, block_size,
                 physical_stride, workspace):
    """Map logical indices and pack each overlapping physical row once.

    Consume the existing logical window in place without modifying it. The
    returned indices are private because sparse kernels may sort their input.
    """
    rows, width = logical.shape
    count = rows + num_segments * (width - 1)
    compact = torch.empty((rows, width), dtype=torch.int32, device=logical.device)
    slots = torch.full((count,), -1, dtype=torch.int32, device=logical.device)
    _pack_segments[(rows,)](
        logical, owners, table, compact, slots, logical.stride(0),
        table.stride(0), table.shape[1], num_segments, pages.shape[0] * pages.shape[1],
        physical_stride, block_size, width, num_warps=2,
    )
    kv = workspace[:count].view(count, 1, 576)
    _unpack_fp8[(count,)](
        pages.view(torch.float8_e4m3fn), pages.view(torch.float32),
        pages.view(torch.bfloat16), slots, kv, num_warps=2,
    )
    return kv, compact.unsqueeze(1)
