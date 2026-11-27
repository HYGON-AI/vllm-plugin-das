# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU bookkeeping for bounded physical slots; no cache tensors are allocated.

Resident block zero is the upstream host/null sentinel. ``capacity`` counts
usable blocks, so a worker cache needs ``capacity + 1`` physical blocks.
Host block zero is usable. A host slot remains owned for the page's lifetime.
"""

from __future__ import annotations

import heapq
from collections import Counter

from .lease import LeaseError, LeaseManager

PageKey = tuple[str, int]


class SlotCapacityError(RuntimeError):
    """The bounded pool has no room for an allocation."""


class PageSlotPool:
    """Deterministic lowest-slot allocation with explicit transfer pins."""

    def __init__(self, capacity: int, *, first_block_id: int = 0) -> None:
        if capacity < 0 or first_block_id < 0:
            raise ValueError("capacity and first_block_id must be non-negative")
        self.capacity = capacity
        self.page_to_slot: dict[PageKey, int] = {}
        self._free = list(range(first_block_id, first_block_id + capacity))
        self._pins: Counter[PageKey] = Counter()

    @property
    def free_count(self) -> int:
        return len(self._free)

    def allocate(self, page: PageKey) -> int:
        if page in self.page_to_slot:
            return self.page_to_slot[page]
        if not self._free:
            raise SlotCapacityError("page slot pool is full")
        slot = heapq.heappop(self._free)
        self.page_to_slot[page] = slot
        return slot

    def pin(self, page: PageKey) -> None:
        if page not in self.page_to_slot:
            raise KeyError(page)
        self._pins[page] += 1

    def unpin(self, page: PageKey) -> None:
        if not self._pins[page]:
            raise LeaseError(f"page {page} has no slot pin")
        self._pins[page] -= 1
        if not self._pins[page]:
            del self._pins[page]

    def is_pinned(self, page: PageKey) -> bool:
        return bool(self._pins[page])

    def free(self, page: PageKey) -> None:
        if self.is_pinned(page):
            raise LeaseError(f"page {page} has an in-flight slot pin")
        slot = self.page_to_slot.pop(page, None)
        if slot is not None:
            heapq.heappush(self._free, slot)


class ResidentSlotPool(PageSlotPool):
    def __init__(self, capacity: int) -> None:
        super().__init__(capacity, first_block_id=1)


class HostPageSlotPool(PageSlotPool):
    """Host slot ownership, separate from runtime.HiSparseHostPool's backing.

    Pass the runtime pool as ``backing_pool`` when byte storage is available;
    the scheduler only needs the block count and never allocates/pins memory.
    """

    def __init__(self, capacity: int, *, backing_pool=None) -> None:
        super().__init__(capacity)
        self.backing_pool = backing_pool


class HiSparseManagerGlue:
    """Share slot pools across requests and pin both tiers during transfers."""

    def __init__(self, resident_capacity: int, host_capacity: int,
                 num_resident_groups: int = 1) -> None:
        if num_resident_groups < 1:
            raise ValueError("num_resident_groups must be positive")
        capacities = ([resident_capacity] * num_resident_groups
                      if isinstance(resident_capacity, int) else list(resident_capacity))
        if len(capacities) != num_resident_groups:
            raise ValueError("supply one resident capacity per group")
        self.resident_groups = tuple(ResidentSlotPool(n) for n in capacities)
        self.resident = self.resident_groups[0]  # single-group compatibility
        self.host = HostPageSlotPool(host_capacity)
        self._next_transfer_id = 1

    @property
    def resident_capacity(self) -> int:
        if len(self.resident_groups) == 1:
            return self.resident.capacity
        return min(pool.capacity for pool in self.resident_groups)

    @property
    def resident_free_count(self) -> int:
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None:
            return reclaimer.free_count
        if len(self.resident_groups) == 1:
            return self.resident.free_count
        return min(pool.free_count for pool in self.resident_groups)

    def allocate_resident(self, page: PageKey) -> tuple[int, ...]:
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None:
            ids = reclaimer.allocate_resident(page)
            for pool, block in zip(self.resident_groups, ids):
                if page not in pool.page_to_slot:
                    pool._free.remove(block)
                    heapq.heapify(pool._free)
                    pool.page_to_slot[page] = block
            return ids
        if any(page not in pool.page_to_slot and not pool.free_count
               for pool in self.resident_groups):
            raise SlotCapacityError("a resident group is full")
        return tuple(pool.allocate(page) for pool in self.resident_groups)

    def free_resident(self, page: PageKey) -> None:
        if any(pool.is_pinned(page) for pool in self.resident_groups):
            raise LeaseError(f"page {page} has an in-flight slot pin")
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None and page in self.resident.page_to_slot:
            reclaimer.release_resident(page)
        for pool in self.resident_groups:
            pool.free(page)

    def next_transfer_id(self) -> int:
        transfer_id = self._next_transfer_id
        self._next_transfer_id += 1
        return transfer_id

    def pin_transfer(self, page: PageKey, leases: LeaseManager, step: int) -> None:
        # Validate both allocations before acquiring any pin.
        if (any(page not in pool.page_to_slot for pool in self.resident_groups)
                or page not in self.host.page_to_slot):
            raise KeyError(page)
        leases.acquire_transfer(page[1], step=step)
        for pool in self.resident_groups:
            pool.pin(page)
        self.host.pin(page)

    def unpin_transfer(self, page: PageKey, leases: LeaseManager) -> None:
        for pool in self.resident_groups:
            pool.unpin(page)
        self.host.unpin(page)
        leases.release(page[1])

    def free_page(self, page: PageKey, leases: LeaseManager) -> None:
        if (leases.is_pinned(page[1]) or any(p.is_pinned(page) for p in self.resident_groups)
                or self.host.is_pinned(page)):
            raise LeaseError(f"page {page} is leased")
        self.free_resident(page)
        self.host.free(page)
        leases.tracker.pages.pop(page[1], None)
