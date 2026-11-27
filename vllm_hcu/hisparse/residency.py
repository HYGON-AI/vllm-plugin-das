# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Residency state machine for HiSparse host/GPU page transitions (P2 prep).

Ported half of the upstream coordinator's residency bookkeeping, isolated from
the connector/runtime so it can be unit-tested on CPU.  The rules implemented
here are the ones the upstream coordinator relies on:

* every logical page is either RESIDENT, SPILLING, HOST or RESTORING;
* the ACTIVE_TAIL_PAGES newest pages of a request are pinned (a page written by
  an in-flight step must never be handed out underneath it);
* spill candidates are chosen oldest-first among unpinned dirty/resident pages;
* a spill budget is enforced and a page can only be handed to the writer once
  it is fully SPILLING -> HOST.

The GPU/host data movement itself stays in the backend (not modelled here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class PageState(str, Enum):
    RESIDENT = "resident"
    SPILLING = "spilling"
    HOST = "host"
    RESTORING = "restoring"


@dataclass
class PageRecord:
    page_id: int
    state: PageState = PageState.RESIDENT
    last_touched_step: int = 0
    dirty: bool = False


@dataclass
class ResidencyTracker:
    """Track page residency for one request/group and plan spill/restore work."""

    active_tail_pages: int = 2
    pages: dict[int, PageRecord] = field(default_factory=dict)

    # ---- registration / access -------------------------------------------
    def register(self, page_id: int, step: int = 0) -> PageRecord:
        record = self.pages.get(page_id)
        if record is None:
            record = PageRecord(page_id=page_id, last_touched_step=step)
            self.pages[page_id] = record
        return record

    def touch(self, page_id: int, step: int, dirty: bool = False) -> PageRecord:
        record = self.register(page_id, step)
        record.last_touched_step = step
        record.dirty = record.dirty or dirty
        return record

    # ---- queries ---------------------------------------------------------
    def count(self, state: PageState) -> int:
        return sum(1 for r in self.pages.values() if r.state is state)

    def resident_ids(self) -> list[int]:
        return [r.page_id for r in self.pages.values() if r.state is PageState.RESIDENT]

    def pinned_ids(self) -> list[int]:
        """The ``active_tail_pages`` most recently touched resident pages."""
        resident = [r for r in self.pages.values() if r.state is PageState.RESIDENT]
        resident.sort(key=lambda r: r.last_touched_step, reverse=True)
        return [r.page_id for r in resident[: self.active_tail_pages]]

    # ---- transitions -----------------------------------------------------
    def plan_spill(
        self,
        budget: int,
        current_step: int,
        *,
        pinned: set[int] | None = None,
    ) -> list[int]:
        """Return up to ``budget`` page ids to spill (oldest unpinned first)."""
        if budget <= 0:
            return []
        pinned = set(pinned or ()) | set(self.pinned_ids())
        candidates = [
            r
            for r in self.pages.values()
            if r.state is PageState.RESIDENT and r.page_id not in pinned
        ]
        candidates.sort(key=lambda r: (not r.dirty, r.last_touched_step))
        chosen = candidates[:budget]
        for r in chosen:
            r.state = PageState.SPILLING
        return [r.page_id for r in chosen]

    def complete_spill(self, page_id: int) -> None:
        record = self.pages[page_id]
        if record.state is not PageState.SPILLING:
            raise ValueError(f"page {page_id} is not spilling: {record.state}")
        record.state = PageState.HOST
        record.dirty = False

    def begin_restore(self, page_id: int, step: int) -> None:
        record = self.pages[page_id]
        if record.state is not PageState.HOST:
            raise ValueError(f"page {page_id} is not on host: {record.state}")
        record.state = PageState.RESTORING
        record.last_touched_step = step

    def complete_restore(self, page_id: int, step: int, dirty: bool = False) -> None:
        record = self.pages[page_id]
        if record.state is not PageState.RESTORING:
            raise ValueError(f"page {page_id} is not restoring: {record.state}")
        record.state = PageState.RESIDENT
        record.last_touched_step = step
        record.dirty = dirty

    def evict_to_host(self, page_id: int) -> None:
        """Direct eviction used when the host pool already holds the bytes."""
        record = self.pages[page_id]
        record.state = PageState.HOST
        record.dirty = False
