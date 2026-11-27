# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Page leases on top of the residency state machine (P1-remainder, CPU-only).

Why
---
Upstream ``HiSparse{Source,Hot,Resident}Manager`` (vLLM main,
``single_type_kv_cache_manager.py:2821-3386``) hand out *leases* on blocks that a
step may touch, and a lease forbids spilling the page underneath the consumer.
The wheel's ``SingleTypeKVCacheManager`` has no such concept, so this module
reproduces that bookkeeping on top of ``residency.py``:

* :class:`LeaseManager` owns a :class:`ResidencyTracker` (page states), a pin
  count per page and a capacity;
* ``acquire``/``release`` are the lease operations; a page with a non-zero pin
  can never be planned for spill (that is the safety property the upstream
  manager relies on);
* ``plan_evictions`` asks the tracker for spill candidates while passing the
  pinned set, so the plan is legal by construction;
* ``stats`` exposes the counters Prometheus/HiSparse stats consume.

This is control-plane only: no tensors, no CUDA, CPU-testable.  Wiring it into
the wheel managers is the P1-remainder step that also needs their
``Params``/block-table interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .residency import PageState, ResidencyTracker


class LeaseError(RuntimeError):
    """An illegal lease operation (double release, lease on a non-resident page)."""


@dataclass
class LeaseManager:
    """Pin-count bookkeeping + spill planning on top of :class:`ResidencyTracker`."""

    capacity: int
    active_tail_pages: int = 2
    tracker: ResidencyTracker = field(
        default_factory=lambda: ResidencyTracker(active_tail_pages=2)
    )
    _pins: dict[int, int] = field(default_factory=dict, init=False)
    _acquires: int = 0
    _releases: int = 0
    _rejected: int = 0

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("LeaseManager capacity must be positive")
        # Keep the tracker's tail policy in sync with the manager's.
        self.tracker.active_tail_pages = self.active_tail_pages

    # ---- page lifecycle --------------------------------------------------
    def register(self, page_id: int, step: int = 0) -> None:
        """Make a page known to the tracker (resident by default)."""
        if page_id not in self.tracker.pages and len(self.tracker.pages) >= self.capacity:
            raise LeaseError(
                f"LeaseManager is full ({self.capacity} pages); spill before registering"
            )
        self.tracker.register(page_id, step=step)

    def touch(self, page_id: int, step: int, dirty: bool = False) -> None:
        """Record an access (also refreshes the residency tracker's LRU order)."""
        self.register(page_id, step=step)
        self.tracker.touch(page_id, step, dirty=dirty)

    # ---- leases ----------------------------------------------------------
    def acquire(self, page_id: int, *, step: int, dirty: bool = False) -> None:
        """Take a lease on a resident page; the page cannot be spilled while held."""
        record = self.tracker.pages.get(page_id)
        if record is None:
            self._rejected += 1
            raise LeaseError(f"page {page_id} is not registered")
        if record.state is not PageState.RESIDENT:
            self._rejected += 1
            raise LeaseError(
                f"page {page_id} is {record.state.value}, not resident; restore it first"
            )
        self.tracker.touch(page_id, step=step, dirty=dirty)
        self._pins[page_id] = self._pins.get(page_id, 0) + 1
        self._acquires += 1

    def release(self, page_id: int) -> None:
        """Drop one lease; releasing an unleased page is an error."""
        held = self._pins.get(page_id, 0)
        if held <= 0:
            raise LeaseError(f"page {page_id} has no lease to release")
        if held == 1:
            self._pins.pop(page_id)
        else:
            self._pins[page_id] = held - 1
        self._releases += 1

    def acquire_transfer(self, page_id: int, *, step: int) -> None:
        """Pin a source/destination before beginning a spill or restore.

        Compute leases still require RESIDENT. Transfer leases also allow HOST
        because a restore owns its allocated destination before bytes arrive.
        The caller transitions the page immediately after acquiring this pin.
        """
        record = self.tracker.pages.get(page_id)
        if record is None or record.state not in (PageState.RESIDENT, PageState.HOST):
            raise LeaseError(f"page {page_id} cannot begin another transfer")
        self._pins[page_id] = self._pins.get(page_id, 0) + 1
        self._acquires += 1

    # ---- queries ---------------------------------------------------------
    def pin_count(self, page_id: int) -> int:
        return self._pins.get(page_id, 0)

    def pinned_ids(self) -> set[int]:
        return set(self._pins)

    def is_pinned(self, page_id: int) -> bool:
        return page_id in self._pins

    @property
    def resident_pages(self) -> int:
        return self.tracker.count(PageState.RESIDENT)

    # ---- eviction planning ----------------------------------------------
    def plan_evictions(self, budget: int, step: int) -> list[int]:
        """Spill up to ``budget`` pages, never a page with an outstanding lease.

        Returns the chosen page ids (already marked ``SPILLING`` by the tracker).
        """
        if budget <= 0:
            return []
        return self.tracker.plan_spill(budget, step, pinned=set(self._pins))

    def complete_spill(self, page_id: int) -> None:
        """Mark a planned spill finished; fails if the page is still leased."""
        if self.is_pinned(page_id):
            raise LeaseError(f"page {page_id} is leased; cannot complete spill")
        self.tracker.complete_spill(page_id)

    def stats(self) -> dict[str, int]:
        """Counters consumed by the HiSparse connector stats."""
        return {
            "capacity": self.capacity,
            "known_pages": len(self.tracker.pages),
            "resident_pages": self.resident_pages,
            "pinned_pages": len(self._pins),
            "pinned_leases": sum(self._pins.values()),
            "host_pages": self.tracker.count(PageState.HOST),
            "spilling_pages": self.tracker.count(PageState.SPILLING),
            "restoring_pages": self.tracker.count(PageState.RESTORING),
            "acquires": self._acquires,
            "releases": self._releases,
            "rejected": self._rejected,
        }


__all__ = ["LeaseManager", "LeaseError"]
