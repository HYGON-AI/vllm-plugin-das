# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the coordinator state-machine slice."""

from __future__ import annotations

import pytest

from vllm_hcu.hisparse.coordinator_state import (
    HiSparseCoordinator,
    HiSparseRequestState,
    ImportReservationTracker,
    PendingPublication,
    PendingSpill,
    promotion_budget,
)


class TestDataclasses:
    def test_request_state_defaults(self):
        st = HiSparseRequestState()
        assert st.valid_pages == set()
        assert st.ready_prefix_pages == 0
        assert st.publication is None
        assert st.synced_pages == 0
        assert st.stale_pages == set()

    def test_pending_publication(self):
        pub = PendingPublication(request="r", num_computed_tokens=64, num_pages=4,
                                 retention_interval=None, replay_boundaries=(0, 32))
        assert pub.detached_blocks is None
        assert pub.num_cached_blocks == 0
        assert pub.replay_boundaries == (0, 32)

    def test_pending_spill(self):
        st = HiSparseRequestState()
        spill = PendingSpill(transfer_id=1, page=("r", 0), request_state=st,
                             host_block="hb", resident_blocks=("a", "b"))
        assert spill.restore is False
        assert spill.worker_completions == 0
        assert spill.enqueue_applied is False


class TestPromotionBudget:
    def test_spare_divided_by_managers(self):
        assert promotion_budget(free_blocks=100, transition_watermark=40,
                                num_resident_managers=3) == 20

    def test_no_spare(self):
        assert promotion_budget(10, 40, 2) == 0

    def test_invalid_managers(self):
        with pytest.raises(ValueError):
            promotion_budget(10, 0, 0)


class TestImportReservations:
    def test_size_is_consumed_by_next_record(self):
        t = ImportReservationTracker()
        t.size_import("r1", 8)
        t.record_pending_host_import("r1", 64)
        assert t.import_pages["r1"] == 8
        assert t.pending_imports["r1"] == 64
        assert t.sized_import is None

    def test_size_of_other_request_is_discarded(self):
        t = ImportReservationTracker()
        t.size_import("rejected", 5)
        t.record_pending_host_import("admitted", 32)
        assert "admitted" in t.pending_imports
        assert "admitted" not in t.import_pages
        assert t.sized_import is None

    def test_reservation_arithmetic(self):
        t = ImportReservationTracker()
        t.size_import("r1", 10)
        t.record_pending_host_import("r1", 80)
        t.update_import_reservation("r1", 4)  # holds 4 of 10 pages
        assert t.reserved_import_pages == 6
        t.update_import_reservation("r1", 10)  # done holding
        assert t.reserved_import_pages == 0
        assert "r1" not in t.import_pages

    def test_updates_sum_across_requests(self):
        t = ImportReservationTracker()
        for rid, pages, held in (("a", 8, 3), ("b", 4, 0)):
            t.size_import(rid, pages)
            t.record_pending_host_import(rid, pages * 16)
            t.update_import_reservation(rid, held)
        assert t.reserved_import_pages == 5 + 4

    def test_update_without_import_is_noop(self):
        t = ImportReservationTracker()
        t.update_import_reservation("nope", 3)
        assert t.reserved_import_pages == 0

    def test_validation(self):
        t = ImportReservationTracker()
        with pytest.raises(ValueError):
            t.size_import("r", -1)
        with pytest.raises(ValueError):
            t.record_pending_host_import("r", 0)

    def test_record_clears_resident_flag(self):
        t = ImportReservationTracker()
        t.resident_requests.add("r")
        t.record_pending_host_import("r", 16)
        assert "r" not in t.resident_requests

    def test_finish_success_calls_complete(self):
        t = ImportReservationTracker()
        calls = []
        t.record_pending_host_import("r", 64)
        t.finish_host_import("r", failed=False,
                             on_complete=lambda rid, n: calls.append((rid, n)))
        assert calls == [("r", 64)]
        assert "r" not in t.pending_imports

    def test_finish_failure_skips_complete(self):
        t = ImportReservationTracker()
        calls = []
        t.record_pending_host_import("r", 64)
        t.finish_host_import("r", failed=True,
                             on_complete=lambda rid, n: calls.append((rid, n)))
        assert calls == []

    def test_finish_unknown_request_noop(self):
        t = ImportReservationTracker()
        t.finish_host_import("unknown", failed=False,
                             on_complete=lambda rid, n: pytest.fail("called"))


class TestCompleteBookkeeping:
    def test_complete_sets_prefix_pages(self):
        t = ImportReservationTracker()
        state = HiSparseRequestState()
        t.record_pending_host_import("r", 256)
        out = t.complete_host_import_bookkeeping(
            "r", 256, block_size=64, get_state=lambda _r: state)
        assert out is state
        assert state.valid_pages == set(range(4))
        assert state.ready_prefix_pages == 4
        assert state.copies_recorded_blocks == 0

    def test_complete_without_restore_bumps_copies(self):
        t = ImportReservationTracker()
        state = HiSparseRequestState()
        t.record_pending_host_import("r", 128)
        t.complete_host_import_bookkeeping(
            "r", 128, block_size=64, restore=False, get_state=lambda _r: state)
        assert state.copies_recorded_blocks == 2

    def test_complete_skipped_without_managers(self):
        t = ImportReservationTracker()
        assert t.complete_host_import_bookkeeping(
            "r", 64, block_size=64, has_resident_managers=False) is None

    def test_complete_validation(self):
        t = ImportReservationTracker()
        with pytest.raises(ValueError):
            t.complete_host_import_bookkeeping("r", 64, block_size=0)


class TestDeferred:
    def test_coordinator_construction_points_at_p2(self):
        with pytest.raises(NotImplementedError):
            HiSparseCoordinator()
