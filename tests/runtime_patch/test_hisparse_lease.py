# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the HiSparse page lease layer."""

from __future__ import annotations

import pytest

from vllm_hcu.hisparse.lease import LeaseError, LeaseManager
from vllm_hcu.hisparse.residency import PageState


class TestLifecycle:
    def test_register_and_touch(self):
        m = LeaseManager(capacity=4)
        m.register(1, step=2)
        m.touch(1, step=3, dirty=True)
        assert m.tracker.pages[1].last_touched_step == 3
        assert m.tracker.pages[1].dirty is True

    def test_capacity_enforced_on_register(self):
        m = LeaseManager(capacity=1)
        m.register(0)
        with pytest.raises(LeaseError):
            m.register(1)

    def test_invalid_capacity(self):
        with pytest.raises(ValueError):
            LeaseManager(capacity=0)

    def test_acquire_release_counts(self):
        m = LeaseManager(capacity=2)
        m.register(5)
        m.acquire(5, step=1)
        m.acquire(5, step=1)
        assert m.pin_count(5) == 2 and m.is_pinned(5)
        m.release(5)
        assert m.pin_count(5) == 1
        m.release(5)
        assert not m.is_pinned(5)

    def test_release_without_lease_raises(self):
        m = LeaseManager(capacity=1)
        m.register(0)
        with pytest.raises(LeaseError):
            m.release(0)

    def test_acquire_unknown_page_raises(self):
        m = LeaseManager(capacity=1)
        with pytest.raises(LeaseError):
            m.acquire(9, step=0)
        assert m.stats()["rejected"] == 1

    def test_acquire_requires_resident(self):
        m = LeaseManager(capacity=2, active_tail_pages=0)
        m.register(0, step=0)
        m.register(1, step=1)
        m.plan_evictions(1, step=2)          # page 0 -> SPILLING
        m.complete_spill(0)
        with pytest.raises(LeaseError, match="not resident"):
            m.acquire(0, step=3)

    def test_acquire_refreshes_lru(self):
        m = LeaseManager(capacity=3, active_tail_pages=0)
        for p in range(3):
            m.register(p, step=p)
        m.acquire(0, step=10)
        assert m.tracker.pages[0].last_touched_step == 10


class TestEvictionPlanning:
    def test_leases_block_spill(self):
        m = LeaseManager(capacity=3, active_tail_pages=0)
        for p in range(3):
            m.register(p, step=p)
        m.acquire(0, step=0)
        spilled = m.plan_evictions(3, step=5)
        assert 0 not in spilled
        assert spilled == [1, 2]  # oldest unpinned first (page 0 pinned)

    def test_budget_zero_noop(self):
        m = LeaseManager(capacity=2)
        m.register(0)
        assert m.plan_evictions(0, step=1) == []
        assert m.tracker.count(PageState.RESIDENT) == 1

    def test_complete_spill_requires_spilling_state(self):
        m = LeaseManager(capacity=2, active_tail_pages=0)
        m.register(0, step=0)
        m.register(1, step=1)
        spilled = m.plan_evictions(1, step=2)   # page 0 -> SPILLING
        assert spilled == [0]
        m.complete_spill(0)
        with pytest.raises(ValueError):
            m.complete_spill(0)  # already on host

    def test_restore_then_acquire(self):
        m = LeaseManager(capacity=2, active_tail_pages=0)
        m.register(0, step=0)
        m.register(1, step=1)
        m.plan_evictions(1, step=2)
        m.complete_spill(0)
        m.tracker.begin_restore(0, step=10)
        m.tracker.complete_restore(0, step=11)
        m.acquire(0, step=12)
        assert m.pin_count(0) == 1


class TestStats:
    def test_stats_counters(self):
        m = LeaseManager(capacity=4, active_tail_pages=0)
        for p in range(3):
            m.register(p, step=p)
        m.acquire(0, step=1)
        m.acquire(0, step=2)
        m.release(0)
        m.plan_evictions(1, step=3)  # page 1 -> SPILLING
        m.complete_spill(1)
        st = m.stats()
        assert st["capacity"] == 4
        assert st["known_pages"] == 3
        assert st["resident_pages"] == 2
        assert st["pinned_pages"] == 1
        assert st["pinned_leases"] == 1
        assert st["host_pages"] == 1
        assert st["spilling_pages"] == 0
        assert st["acquires"] == 2 and st["releases"] == 1

    def test_rejected_counter(self):
        m = LeaseManager(capacity=1)
        with pytest.raises(LeaseError):
            m.acquire(1, step=0)
        with pytest.raises(LeaseError):
            m.release(1)
        assert m.stats()["rejected"] == 1
