# SPDX-License-Identifier: Apache-2.0
"""Batch-local KV reuse for compressed sparse attention during prefill."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton


@dataclass(frozen=True)
class Layout:
    bounds: list[tuple[int, int, int]]
    segments: list[tuple[int, int]]
    count: int
    width: int


def plan_layout(requests, lengths, queries):
    """Use one context per request, including all its local query segments."""
    if not lengths or len(lengths) != len(requests) or min(lengths) < 0:
        return None
    # A segment's table only needs to cover its own live prefix. Pick the
    # longest segment as the source and keep the per-segment mask below.
    sources = {}
    for row, (request, length) in enumerate(zip(requests, lengths)):
        if request not in sources or length > lengths[sources[request]]:
            sources[request] = row

    width = max(lengths)
    count = sum(lengths[row] for row in sources.values())
    if not should_stage(queries, count, width):
        return None
    bounds = []
    starts = {}
    start = 0
    for request, row in sources.items():
        starts[request] = start
        if lengths[row]:
            bounds.append((row, start, lengths[row]))
        start += lengths[row]
    segments = [(starts[r], length) for r, length in zip(requests, lengths)]
    return Layout(bounds, segments, count, width)


def should_stage(queries: int, count: int, width: int) -> bool:
    """Check gather cost and locality against the paged 2048-key kernel."""
    # Cap the initial gather per query. As contexts widen, dispersed BF16
    # reads also get more expensive, even at the same total gathered rows.
    # Fit both budgets below the measured gfx936 crossover, accounting for
    # page mapping once per batch and unpacking on every compressed layer.
    return (
        0 < count <= 768 * queries
        and count + queries * width / 512 <= 65536 + 512 * queries
    )


@dataclass
class BatchPlan:
    layout: Layout
    slots: torch.Tensor | None = None
    segments: torch.Tensor | None = None
    stride: int | None = None
    source: torch.Tensor | None = None
    block_size: int | None = None

    def prepare(self, table, block_size, stride):
        """Share immutable slot addresses, never layer KV or top-k indices."""
        if self.slots is not None:
            # Cache groups can have equal strides but different page tables.
            # A plan belongs to one batch and the exact table it was built for.
            return (self.source is table and self.block_size == block_size
                    and self.stride == stride)
        layout = self.layout
        if (table.ndim != 2 or table.stride(1) != 1
                or table.shape[0] < len(layout.segments)
                or table.shape[1] * block_size < layout.width):
            return False
        # One small non-blocking copy per metadata object. No device reads
        # from Python, even for disjoint PCP segments of one request.
        data = [v for row in layout.bounds for v in row]
        split = len(data)
        data.extend(v for row in layout.segments for v in row)
        gpu = torch.tensor(data, dtype=torch.int32, pin_memory=True).to(
            table.device, non_blocking=True
        )
        self.segments = gpu[split:].view(-1, 2)
        self.slots = map_slots(
            table, gpu[:split].view(-1, 3), layout.width, layout.count, block_size, stride,
        )
        self.stride = stride
        self.source = table
        self.block_size = block_size
        return True


@triton.jit
def _map_slots(Table, Bounds, Slots, TableStride, PhysicalStride,
               BLOCK: tl.constexpr, TILE: tl.constexpr):
    owner = tl.program_id(1) * 3
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    request = tl.load(Bounds + owner)
    start = tl.load(Bounds + owner + 1)
    length = tl.load(Bounds + owner + 2)
    live = pos < length
    page = tl.load(Table + request.to(tl.int64) * TableStride + pos // BLOCK,
                   live, -1)
    slot = page.to(tl.int64) * PhysicalStride + pos % BLOCK
    tl.store(Slots + start + pos, tl.where(page >= 0, slot, -1), live)


@triton.jit
def _unpack(Data, Scale, Rope, Slots, Out, N, Capacity, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.load(Slots + row, row < N, -1).to(tl.int64)
    valid = (slot >= 0) & (slot < Capacity)
    x = tl.arange(0, 512)
    y = tl.arange(0, 64)
    value = tl.load(Data + slot[:, None] * 656 + x[None, :], valid[:, None], 0.)
    scale = tl.load(
        Scale + slot[:, None] * 164 + 128 + x[None, :] // 128, valid[:, None], 0.,
    )
    pe = tl.load(Rope + slot[:, None] * 328 + 264 + y[None, :], valid[:, None], 0.)
    tl.store(
        Out + row[:, None] * 576 + x[None, :],
        value.to(tl.float32) * scale, row[:, None] < N,
    )
    tl.store(Out + row[:, None] * 576 + 512 + y[None, :], pe, row[:, None] < N)


@triton.jit
def _rebase(Indices, Owners, Segments, Slots, Dest, NR, Capacity, K: tl.constexpr):
    row = tl.program_id(0)
    segment = tl.load(Owners + row)
    live = (segment >= 0) & (segment < NR)
    start = tl.load(Segments + segment * 2, live, 0)
    length = tl.load(Segments + segment * 2 + 1, live, 0)
    col = tl.arange(0, K)
    offset = row * K + col
    idx = tl.load(Indices + offset)
    valid = (idx >= 0) & (idx < length)
    slot = tl.load(Slots + start + idx, valid, -1)
    # Do not attend to a zero-filled row when a KV page is absent.
    valid = valid & (slot >= 0) & (slot < Capacity)
    tl.store(Dest + offset, tl.where(valid, start + idx, -1))


def map_slots(table, bounds, width, count, block_size, stride):
    slots = torch.empty(count, dtype=torch.int32, device=table.device)
    _map_slots[(triton.cdiv(width, 256), len(bounds))](
        table, bounds, slots, table.stride(0), stride, block_size, 256, num_warps=2,
    )
    return slots


def unpack(pages, slots, workspace):
    n = slots.numel()
    kv = workspace[:n].view(n, 1, 576)
    _unpack[(triton.cdiv(n, 4),)](
        pages.view(torch.float8_e4m3fn), pages.view(torch.float32),
        pages.view(torch.bfloat16), slots, kv, n,
        pages.shape[0] * pages.shape[1], 4, num_warps=1,
    )
    return kv


def rebase(logical, owners, segments, slots, capacity):
    dest = torch.empty_like(logical)
    _rebase[(logical.shape[0],)](
        logical, owners, segments, slots, dest, len(segments), capacity,
        logical.shape[1], num_warps=4,
    )
    return dest
