# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests for the HiSparse porting layer (no GPU required)."""

from __future__ import annotations

import pytest
import torch

from vllm_hcu.hisparse import compat, types
from vllm_hcu.hisparse.backend import HCUHiSparseBackend, HiSparseBackend
from vllm_hcu.hisparse.block_pool import SharedEventQueueBlockPool


class TestHostPoolConfig:
    def test_reads_dict_config(self):
        cfg = {"kv_connector_extra_config": {"host_pool_gib": 8}}
        assert compat.hisparse_host_pool_gib(cfg) == 8.0
        assert compat.hisparse_host_pool_bytes(cfg) == 8 * 2**30

    def test_reads_object_config(self):
        class Cfg:
            kv_connector_extra_config = {"host_pool_gib": 2.5}

        assert compat.hisparse_host_pool_gib(Cfg()) == 2.5

    def test_missing_returns_none(self):
        assert compat.hisparse_host_pool_gib(None) is None
        assert compat.hisparse_host_pool_gib({}) is None
        assert compat.hisparse_host_pool_bytes({"kv_connector_extra_config": {}}) is None

    @pytest.mark.parametrize("bad", [0, -1, "8", True, [8]])
    def test_rejects_malformed(self, bad):
        with pytest.raises(ValueError):
            compat.hisparse_host_pool_gib({"kv_connector_extra_config": {"host_pool_gib": bad}})


class TestCompatHelpers:
    def test_suffixes_match_upstream(self):
        assert compat.HISPARSE_HOT_SUFFIX == ".hisparse_hot"
        assert compat.HISPARSE_RESIDENT_SUFFIX == ".hisparse_resident"

    def test_in_piecewise_cudagraph_returns_bool(self):
        assert isinstance(compat.in_piecewise_cudagraph(), bool)

    def test_max_decode_query_len_fallbacks(self):
        class Meta:
            max_decode_query_len = 8

        class Meta2:
            max_query_len = 4

        assert compat.max_decode_query_len(Meta()) == 8
        assert compat.max_decode_query_len(Meta2()) == 4
        assert compat.max_decode_query_len(object()) == 1

    def test_histogram_buckets(self):
        buckets = compat.histogram_buckets("kv_cache_residency")
        assert buckets and all(b > 0 for b in buckets)
        assert buckets == sorted(buckets)
        overridden = compat.histogram_buckets(
            "kv_cache_residency", overrides=[10.0, 1.0, 5.0]
        )
        assert overridden == [1.0, 5.0, 10.0]

    def test_pin_tensor_requires_pinned_or_upstream_support(self):
        # 0.28.1 wheel path: unpinned CPU tensor must not be silently accepted.
        cpu = torch.empty(4)
        try:
            compat.pin_tensor(cpu)
        except RuntimeError as exc:
            assert "page-locked" in str(exc)
        else:  # upstream host_memory present: pin succeeded
            compat.unpin_tensor(cpu)
        compat.unpin_tensor(cpu)  # always safe


class TestTypes:
    def test_page_transfer_frozen(self):
        t = types.SparseKVPageTransfer(
            transfer_id=1, host_block_id=2, resident_block_ids=(3, 4)
        )
        assert t.restore is False
        with pytest.raises(Exception):
            t.transfer_id = 9  # frozen

    def test_offload_command_mutable(self):
        cmd = types.SparseKVOffloadCommand(page_transfers=[])
        cmd.page_transfers.append(
            types.SparseKVPageTransfer(1, 2, (3,), restore=True)
        )
        assert len(cmd.page_transfers) == 1

    def test_active_tail_pages(self):
        assert types.ACTIVE_TAIL_PAGES == 2


class TestSharedEventQueueBlockPool:
    def test_queue_delegates_to_owner(self):
        class Owner:
            kv_event_queue = ["evt"]

        class FakePool:
            kv_event_queue = []

        pool = FakePool()
        owner = Owner()
        # call the property descriptors without running BlockPool.__init__
        SharedEventQueueBlockPool.kv_event_queue.fset(pool, [])  # type: ignore[attr-defined]
        pool._event_owner = owner  # type: ignore[attr-defined]
        assert SharedEventQueueBlockPool.kv_event_queue.fget(pool) == ["evt"]  # type: ignore[attr-defined]


class TestHCUBackend:
    def test_contract(self):
        be = HCUHiSparseBackend()
        assert isinstance(be, HiSparseBackend)
        assert be.supports_shared_host_pool is False
        assert be.stats_dtype is torch.uint64

    def test_check_available_reports_blockers(self):
        be = HCUHiSparseBackend()
        with pytest.raises(RuntimeError) as ei:
            be.check_available()
        msg = str(ei.value)
        assert "HiSparse is not available" in msg
        assert "HiSparseHotManager" in msg or "host memory registration" in msg

    def test_data_plane_fails_loudly(self):
        be = HCUHiSparseBackend()
        with pytest.raises(NotImplementedError):
            be.create_cache_ops(None)
        with pytest.raises(NotImplementedError):
            be.create_ipc_event()

    def test_gather_resident_rows(self):
        be = HCUHiSparseBackend()
        source = torch.arange(2 * 3 * 4).reshape(2, 3, 4).to(torch.int32)
        dest = torch.zeros(4, 4, dtype=torch.int32)
        row_ids = torch.tensor([0, 4, 5, 1], dtype=torch.int32)  # block 0 row 0, block 1 row 1-2, block 0 row 1
        be.gather_resident_rows(source, dest, row_ids)
        expected = torch.stack([
            source[0, 0], source[1, 1], source[1, 2], source[0, 1]
        ])
        assert torch.equal(dest, expected)

    def test_swap_blocks_batch_fallback(self):
        be = HCUHiSparseBackend()
        src = torch.arange(16, dtype=torch.uint8)
        dst = torch.zeros(16, dtype=torch.uint8)
        be.swap_blocks_batch(src, dst, torch.tensor([4, 6, 6]))
        assert torch.equal(dst, src)

    def test_swap_blocks_batch_rejects_bad_size(self):
        be = HCUHiSparseBackend()
        with pytest.raises(ValueError):
            be.swap_blocks_batch(
                torch.zeros(4, dtype=torch.uint8),
                torch.zeros(4, dtype=torch.uint8),
                torch.tensor([5]),
            )
