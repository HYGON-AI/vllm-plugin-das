# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the connector metadata/scheduler shell."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_hcu.hisparse.connector_meta import (
    HiSparseConnector,
    HiSparseConnectorMetadata,
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)


class TestMetadata:
    def test_empty_has_no_work(self):
        meta = HiSparseConnectorMetadata.empty()
        assert meta.command is None
        assert meta.host_block_copies == ()
        assert meta.source_block_ids == ()
        assert meta.row_mirrors == {}
        assert meta.all_context_pages_resident is False
        assert meta.residency_updates == {}
        assert meta.has_work() is False

    def test_any_field_means_work(self):
        assert HiSparseConnectorMetadata(
            command=object(), host_block_copies=(), source_block_ids=(),
            row_mirrors={}, all_context_pages_resident=True,
            residency_updates={}).has_work()
        assert HiSparseConnectorMetadata(
            command=None, host_block_copies=(), source_block_ids=(5,),
            row_mirrors={}, all_context_pages_resident=False,
            residency_updates={}).has_work()

    def test_worker_metadata_aggregate_adds_counts(self):
        a = HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts={1: 2, 3: 1},
            completed_transfer_counts={1: 1},
            completed_host_copy_dst_ids=(7,),
        )
        b = HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts={1: 3, 2: 4},
            completed_transfer_counts={3: 2},
            completed_host_copy_dst_ids=(9, 7),
        )
        merged = a.aggregate(b)
        assert merged.enqueued_transfer_counts == {1: 5, 3: 1, 2: 4}
        assert merged.completed_transfer_counts == {1: 1, 3: 2}
        # union, deduplicated
        assert set(merged.completed_host_copy_dst_ids) == {7, 9}
        # aggregation is commutative for counts
        assert b.aggregate(a).enqueued_transfer_counts == merged.enqueued_transfer_counts

    def test_worker_metadata_aggregate_rejects_foreign_type(self):
        with pytest.raises(TypeError):
            HiSparseConnectorWorkerMetadata().aggregate(object())

    def test_worker_metadata_defaults(self):
        empty = HiSparseConnectorWorkerMetadata()
        assert empty.enqueued_transfer_counts == {}
        assert empty.completed_transfer_counts == {}
        assert empty.completed_host_copy_dst_ids == ()
        assert empty.aggregate(empty).enqueued_transfer_counts == {}


class TestSchedulerShell:
    def test_defaults(self):
        s = HiSparseConnectorScheduler(async_speculative=True)
        assert s.coordinator is None
        assert s.async_speculative is True
        assert s.draft_kv_lookahead == 0
        assert s.import_step_tokens == 0
        assert s.requests == {}

    def test_validation(self):
        with pytest.raises(ValueError):
            HiSparseConnectorScheduler(async_speculative=False, draft_kv_lookahead=-1)
        with pytest.raises(ValueError):
            HiSparseConnectorScheduler(async_speculative=False, import_step_tokens=-1)

    def test_bind_coordinator_once(self):
        s = HiSparseConnectorScheduler(async_speculative=False)
        coord = object()
        s.bind_coordinator(coord)
        assert s.coordinator is coord
        with pytest.raises(RuntimeError):
            s.bind_coordinator(object())

    def test_request_registry(self):
        s = HiSparseConnectorScheduler(async_speculative=False)
        s.register_request(SimpleNamespace(req_id="r1"))
        assert set(s.requests) == {"r1"}
        with pytest.raises(ValueError):
            s.register_request(SimpleNamespace())
        s.finish_request("r1")
        assert s.requests == {}

    def test_stats_without_coordinator_is_none(self):
        s = HiSparseConnectorScheduler(async_speculative=False)
        assert s.get_connector_stats() is None

    def test_stats_with_coordinator_defers_to_p3(self):
        s = HiSparseConnectorScheduler(async_speculative=False)
        s.bind_coordinator(object())
        with pytest.raises(NotImplementedError):
            s.get_connector_stats()

    def test_build_meta_defers_to_p3(self):
        s = HiSparseConnectorScheduler(async_speculative=True)
        with pytest.raises(NotImplementedError):
            s.build_connector_meta(object())


class TestConnectorShell:
    def test_connector_needs_connector_arguments(self):
        with pytest.raises(TypeError):
            HiSparseConnector()
