# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Per-request CPU sparse page planning with completion-gated slot reuse."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from .lease import LeaseManager
from .manager_glue import HiSparseManagerGlue, HostPageSlotPool, SlotCapacityError
from .residency import PageState, ResidencyTracker
from .types import SparseKVPageTransfer, SparseKVResidencyUpdate


@dataclass
class ResidencyPlan:
    transfers: list[SparseKVPageTransfer]
    update: SparseKVResidencyUpdate
    spill_candidates: list[int]
    needed_pages: list[int]
    blocked_pages: list[int]


class ResidencyPlanner:
    """Own a request's logical pages, sharing bounded physical pools.

    Top-k values are request-local token offsets (all negative values are
    padding). Multidimensional CPU tensors represent the union across query
    rows/layers. No implicit device-to-host conversion is allowed.

    A plan starts transfers; it does not complete them. Apply/ack spills, then
    plan again to restore into freed slots. ``blocked_pages`` must be empty
    before the selected working set can execute. Compute leases are explicit;
    the optional active-tail policy defaults to zero for sealed-page paging.
    """

    def __init__(
        self, request_id: str, *, block_size: int, manager: HiSparseManagerGlue,
        active_tail_pages: int = 0,
    ) -> None:
        if block_size <= 0 or active_tail_pages < 0:
            raise ValueError("block_size must be positive and active_tail_pages non-negative")
        self.request_id = request_id
        self.block_size = block_size
        self.manager = manager
        self.tracker = ResidencyTracker(active_tail_pages=active_tail_pages)
        # LeaseManager.capacity bounds logical records, not resident slots.
        self.leases = LeaseManager(
            capacity=max(manager.host.capacity, 1), tracker=self.tracker,
            active_tail_pages=active_tail_pages,
        )
        self.pending: dict[int, tuple[int, SparseKVPageTransfer]] = {}
        self.step = 0

    def key(self, page: int) -> tuple[str, int]:
        return self.request_id, page

    def register_pages(
        self, num_pages: int, *, resident_pages=(), dirty: bool = True,
    ) -> None:
        resident = set(resident_pages)
        if num_pages < len(self.tracker.pages) or any(
            p < 0 or p >= num_pages for p in resident
        ):
            raise ValueError("invalid logical page range")
        new_pages = [p for p in range(num_pages) if p not in self.tracker.pages]
        if resident.intersection(self.tracker.pages):
            raise ValueError("resident_pages may only seed newly registered pages")
        if (len(new_pages) > self.manager.host.free_count
                or len(resident) > self.manager.resident_free_count):
            raise SlotCapacityError("insufficient slots to register request pages")
        for page in new_pages:
            self.manager.host.allocate(self.key(page))
            record = self.tracker.register(page)
            if page in resident:
                self.manager.allocate_resident(self.key(page))
                record.dirty = dirty
            else:
                # Caller guarantees these host bytes have been initialized.
                record.state = PageState.HOST

    def needed_pages(self, step_topk_indices) -> list[int]:
        device = getattr(step_topk_indices, "device", None)
        if device is not None:
            if device.type != "cpu":
                raise ValueError("top-k indices must be on CPU")
            step_topk_indices = step_topk_indices.tolist()
        pages: set[int] = set()

        def visit(values):
            for value in values:
                if isinstance(value, (list, tuple)):
                    visit(value)
                elif not isinstance(value, Integral) or isinstance(value, bool):
                    raise ValueError("top-k indices must be integers")
                elif value >= 0:
                    page = int(value) // self.block_size
                    if page not in self.tracker.pages:
                        raise ValueError(f"top-k index {value} has no registered page")
                    pages.add(page)

        visit(step_topk_indices)
        return sorted(pages)

    def spill_candidates(self, needed=()) -> list[int]:
        protected = (set(needed) | self.leases.pinned_ids()
                     | set(self.tracker.pinned_ids()))
        return sorted(
            (page for page, record in self.tracker.pages.items()
             if record.state is PageState.RESIDENT and page not in protected),
            key=lambda page: (self.tracker.pages[page].last_touched_step, page),
        )

    def start_transfer(self, page: int, *, restore: bool) -> SparseKVPageTransfer:
        record = self.tracker.pages[page]
        if restore:
            if record.state is not PageState.HOST:
                raise ValueError("restore requires a HOST page")
            self.manager.allocate_resident(self.key(page))
        elif page not in self.spill_candidates():
            raise ValueError("spill requires an unleased resident page")
        self.manager.pin_transfer(self.key(page), self.leases, self.step)
        if restore:
            self.tracker.begin_restore(page, self.step)
        else:
            record.state = PageState.SPILLING
        transfer = SparseKVPageTransfer(
            transfer_id=self.manager.next_transfer_id(),
            host_block_id=self.manager.host.page_to_slot[self.key(page)],
            resident_block_ids=tuple(p.page_to_slot[self.key(page)]
                                     for p in self.manager.resident_groups),
            restore=restore,
        )
        self.pending[transfer.transfer_id] = page, transfer
        return transfer

    def residency_update(self) -> SparseKVResidencyUpdate:
        pages = sorted(self.tracker.pages)
        return SparseKVResidencyUpdate(pages, tuple(list(
            pool.page_to_slot[self.key(page)]
            if self.tracker.pages[page].state in (PageState.RESIDENT, PageState.SPILLING)
            else 0 for page in pages
        ) for pool in self.manager.resident_groups))

    def plan(
        self, step_topk_indices, host_pool: HostPageSlotPool,
        resident_capacity: int, *, allow_spill: bool = True, step: int | None = None,
    ) -> ResidencyPlan:
        if host_pool is not self.manager.host:
            raise ValueError("host_pool must be the planner's host slot pool")
        if not 0 <= resident_capacity <= self.manager.resident_capacity:
            raise ValueError("resident_capacity exceeds the physical pool")
        needed = self.needed_pages(step_topk_indices)
        if len(needed) > resident_capacity:
            raise SlotCapacityError("top-k working set exceeds resident capacity")
        self.step = self.step + 1 if step is None else step
        for page in needed:
            self.tracker.touch(page, self.step)
        owned = sum(self.key(p) in self.manager.resident.page_to_slot
                    for p in self.tracker.pages)
        free = min(self.manager.resident_free_count, max(resident_capacity - owned, 0))
        missing = [p for p in needed if self.tracker.pages[p].state is PageState.HOST]
        pending_spills = self.tracker.count(PageState.SPILLING)
        budget = max(len(missing) - free - pending_spills,
                     owned - resident_capacity - pending_spills, 0)
        spills = self.spill_candidates(needed)[:budget] if allow_spill else []
        transfers = [self.start_transfer(p, restore=False) for p in spills]
        # Spilling slots are still owned and pinned until completion.
        transfers.extend(self.start_transfer(p, restore=True) for p in missing[:free])
        blocked = [p for p in needed
                   if self.tracker.pages[p].state is not PageState.RESIDENT]
        return ResidencyPlan(transfers, self.residency_update(), spills, needed, blocked)

    def complete_transfer(self, transfer_id: int, *, failed: bool = False) -> int:
        page, transfer = self.pending.pop(transfer_id)
        self.manager.unpin_transfer(self.key(page), self.leases)
        record = self.tracker.pages[page]
        if failed:
            record.state = PageState.HOST if transfer.restore else PageState.RESIDENT
        elif transfer.restore:
            self.tracker.complete_restore(page, self.step)
        else:
            self.leases.complete_spill(page)
        if record.state is PageState.HOST:
            self.manager.free_resident(self.key(page))
        return page

    def free(self) -> None:
        if self.pending or self.leases.pinned_ids():
            raise RuntimeError("request still has transfers or compute leases")
        for page in list(self.tracker.pages):
            self.manager.free_page(self.key(page), self.leases)
