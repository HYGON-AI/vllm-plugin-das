# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests for the HiSparse residency state machine."""

from __future__ import annotations

import pytest

from vllm_hcu.hisparse.residency import PageState, ResidencyTracker


class TestResidency:
    def test_register_and_touch(self):
        t = ResidencyTracker()
        r = t.register(1, step=3)
        assert r.state is PageState.RESIDENT
        r = t.touch(1, step=7, dirty=True)
        assert r.last_touched_step == 7 and r.dirty is True

    def test_active_tail_is_pinned(self):
        t = ResidencyTracker(active_tail_pages=2)
        for i in range(5):
            t.touch(i, step=i)
        assert set(t.pinned_ids()) == {3, 4}
        spill = t.plan_spill(budget=10, current_step=5)
        assert 3 not in spill and 4 not in spill

    def test_spill_oldest_first_and_budget(self):
        t = ResidencyTracker(active_tail_pages=1)
        for i in range(5):
            t.touch(i, step=i)
        spill = t.plan_spill(budget=2, current_step=5)
        assert spill == [0, 1]
        assert t.count(PageState.SPILLING) == 2
        assert t.resident_ids() == [2, 3, 4]

    def test_dirty_pages_preferred(self):
        t = ResidencyTracker(active_tail_pages=1)
        t.touch(0, step=0, dirty=False)
        t.touch(1, step=1, dirty=True)
        t.touch(2, step=2, dirty=False)
        spill = t.plan_spill(budget=1, current_step=3)
        # dirty page 1 is preferred over older-but-clean page 0
        assert spill == [1]

    def test_spill_completion_and_errors(self):
        t = ResidencyTracker(active_tail_pages=1)
        t.touch(0, step=0)
        t.touch(1, step=1)
        spill = t.plan_spill(budget=1, current_step=2)
        assert spill == [0]
        t.complete_spill(0)
        assert t.pages[0].state is PageState.HOST
        assert t.pages[0].dirty is False
        with pytest.raises(ValueError):
            t.complete_spill(0)  # not spilling any more

    def test_restore_cycle(self):
        t = ResidencyTracker(active_tail_pages=1)
        t.touch(0, step=0)
        t.touch(1, step=1)
        t.complete_spill(t.plan_spill(1, 2)[0])
        t.begin_restore(0, step=10)
        assert t.pages[0].state is PageState.RESTORING
        t.complete_restore(0, step=11, dirty=True)
        assert t.pages[0].state is PageState.RESIDENT
        assert t.pages[0].last_touched_step == 11
        with pytest.raises(ValueError):
            t.begin_restore(1, step=12)  # page 1 never left GPU

    def test_evict_to_host(self):
        t = ResidencyTracker()
        t.touch(5, step=1)
        t.evict_to_host(5)
        assert t.pages[5].state is PageState.HOST
        assert t.count(PageState.RESIDENT) == 0

    def test_budget_zero_noop(self):
        t = ResidencyTracker()
        t.touch(0, step=0)
        assert t.plan_spill(0, 1) == []
        assert t.count(PageState.RESIDENT) == 1
