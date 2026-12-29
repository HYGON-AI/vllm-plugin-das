# SPDX-License-Identifier: Apache-2.0
"""Gather active QSA pages for mixed and prefill batches."""

from vllm.triton_utils import tl, triton


MAPPING_TILE = 512


@triton.jit
def _expire_active(mapped, written, checked, clock, requests, states, capacity,
                   ROWS: tl.constexpr, TILE: tl.constexpr):
    # A state may occur several times in speculative decode. Only its first
    # row owns the tile, even if the active request IDs are not consecutive.
    row = tl.program_id(0)
    state = tl.load(requests + row)
    if (state < 0) | (state >= states):
        return
    earlier = tl.arange(0, ROWS)
    ids = tl.load(requests + earlier, mask=earlier < row, other=-1)
    if tl.sum((ids == state).to(tl.int32), axis=0) != 0:
        return
    tile = tl.program_id(1)
    stamp = checked + state * tl.num_programs(1) + tile
    before = tl.load(stamp)
    cols = tile * TILE + tl.arange(0, TILE)
    ptr = mapped + state * capacity + cols
    slots = tl.load(ptr, mask=cols < capacity, other=-1)
    last = tl.load(written + slots, mask=slots >= 0, other=0)
    tl.store(ptr, -1, mask=(slots >= 0) & (last > before))
    # Every warp must consume the previous stamp before publishing the new one.
    tl.debug_barrier()
    tl.store(stamp, tl.load(clock))


def expire_active(mapped, written, checked, clock, requests):
    rows = requests.numel()
    _expire_active[(rows, checked.shape[1])](
        mapped, written, checked, clock, requests, mapped.shape[0], mapped.shape[1],
        ROWS=triton.next_power_of_2(rows), TILE=MAPPING_TILE,
    )


@triton.jit
def _stage_rows(src, dst, table, changed, stride, columns,
                PAGE: tl.constexpr, LANES: tl.constexpr):
    req = tl.program_id(0)
    column = tl.program_id(1)
    idx = req * tl.num_programs(1) + column
    if not tl.load(changed + idx):
        return
    page = tl.load(table + req * stride + column).to(tl.int64)
    target = (req * columns + column).to(tl.int64)
    offsets = tl.arange(0, 1024)
    for i in range(tl.program_id(2), PAGE, LANES):
        data = tl.load(src + (page * PAGE + i) * 1024 + offsets)
        tl.store(dst + (target * PAGE + i) * 1024 + offsets, data)


def stage_rows(src, dst, table, changed, page, columns):
    lanes = 32
    grid = (table.shape[0], table.shape[1], lanes)
    _stage_rows[grid](src, dst, table, changed.contiguous(), table.stride(0),
                      columns, page, lanes)
