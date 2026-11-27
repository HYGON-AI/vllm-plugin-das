# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests for the ported HiSparse connector stats."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("prometheus_client")

from vllm.v1.metrics.stats import KVCacheEvictionEvent  # noqa: E402
from prometheus_client import Counter, Gauge, Histogram  # noqa: E402

from vllm_hcu.hisparse.stats import (  # noqa: E402
    HiSparseKVConnectorStats,
    HiSparsePromMetrics,
)


def _event(lifetime: float, idle: float, gaps: list[float]) -> KVCacheEvictionEvent:
    return KVCacheEvictionEvent(
        lifetime_seconds=lifetime, idle_seconds=idle, reuse_gaps_seconds=gaps
    )


class TestHiSparseKVConnectorStats:
    def test_fresh_container_is_empty(self):
        stats = HiSparseKVConnectorStats()
        assert stats.is_empty()
        assert stats.reduce()["HiSparse hot-buffer hits"] == 0

    def test_record_and_reduce(self):
        stats = HiSparseKVConnectorStats()
        stats.record_snapshot(hits=3, misses=4, host_to_device_bytes=1024)
        stats.record_host_usage(usage=0.25, pending_page_transfers=2)
        stats.record_host_evictions([_event(1.5, 0.5, [0.1, 0.2])])
        reduced = stats.reduce()
        assert reduced["HiSparse hot-buffer hits"] == 3
        assert reduced["HiSparse hot-buffer misses"] == 4
        assert reduced["HiSparse host-to-device bytes"] == 1024
        assert reduced["HiSparse host KV cache usage %"] == 25.0
        assert stats.is_empty() is False

    def test_aggregate_keeps_last_gauge_but_appends_deltas(self):
        left = HiSparseKVConnectorStats()
        left.record_snapshot(1, 0, 10)
        left.record_host_usage(0.10, 1)

        right = HiSparseKVConnectorStats()
        right.record_snapshot(2, 3, 20)
        right.record_host_usage(0.30, 2)

        left.aggregate(right)
        assert left.data["cache_hits"] == [1, 2]
        # level keys keep only the most recent observation
        assert left.data["host_cache_usage_perc"] == [0.10, 0.30]
        assert left.data["pending_page_transfers"] == [1, 2]

    def test_aggregate_with_empty_is_noop(self):
        stats = HiSparseKVConnectorStats()
        stats.record_snapshot(1, 1, 1)
        before = {k: list(v) for k, v in stats.data.items()}
        stats.aggregate(HiSparseKVConnectorStats())
        assert {k: list(v) for k, v in stats.data.items()} == before

    def test_to_dict_is_serializable(self):
        stats = HiSparseKVConnectorStats()
        stats.record_snapshot(1, 2, 3)
        payload = stats.to_dict()
        assert payload["cache_hits"] == [1]


def _fake_config(kv_cache_metrics: bool = False):
    return SimpleNamespace(
        kv_transfer_config=None,
        observability_config=SimpleNamespace(
            kv_cache_metrics=kv_cache_metrics, custom_histogram_buckets=None
        ),
    )


_METRIC_TYPES = {Gauge: Gauge, Counter: Counter, Histogram: Histogram}


class TestHiSparsePromMetrics:
    def test_observe_updates_counters_and_gauges(self):
        prom = HiSparsePromMetrics(
            vllm_config=_fake_config(),
            metric_types=_METRIC_TYPES,
            labelnames=["engine"],
            per_engine_labelvalues={0: ["0"]},
        )
        prom.observe(
            {
                "cache_hits": [2, 3],
                "cache_misses": [1],
                "host_to_device_bytes": [4096],
                "host_cache_usage_perc": [0.1, 0.4],
                "pending_page_transfers": [5],
            }
        )
        assert prom.hisparse_counters["cache_hits"][0]._value.get() == 5
        assert prom.hisparse_gauges["host_cache_usage_perc"][0]._value.get() == 0.4
        assert prom.hisparse_histograms == {}
