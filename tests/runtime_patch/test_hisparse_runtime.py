# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the ported HiSparse runtime helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse import runtime as R


def meta(**kw):
    base = dict(num_decode_tokens=8, num_actual_tokens=8, max_query_len=1, num_reqs=8)
    base.update(kw)
    return SimpleNamespace(**base)


def cfg(*, scheduler=None, attention=None):
    return SimpleNamespace(
        scheduler_config=scheduler
        or SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=16),
        attention_config=attention
        or SimpleNamespace(hisparse_config=None, max_query_len=7),
    )


class TestPredicates:
    def test_decode_batch_true(self):
        assert R.is_hisparse_decode_batch(meta())

    def test_decode_batch_false_cases(self):
        assert not R.is_hisparse_decode_batch(None)
        assert not R.is_hisparse_decode_batch(meta(num_decode_tokens=4))
        assert not R.is_hisparse_decode_batch(meta(max_query_len=2))
        assert not R.is_hisparse_decode_batch(meta(num_reqs=4))

    def test_group_prefetch(self):
        assert R.is_hisparse_group_prefetch_batch(meta(max_query_len=7), 56)
        assert R.is_hisparse_group_prefetch_batch(meta(max_query_len=7), 10)
        assert not R.is_hisparse_group_prefetch_batch(meta(max_query_len=12), 10)
        assert not R.is_hisparse_group_prefetch_batch(meta(num_decode_tokens=1), 56)
        assert not R.is_hisparse_group_prefetch_batch(None, 56)

    def test_max_swap_rows(self):
        scheduler = SimpleNamespace(max_num_batched_tokens=256, max_num_seqs=16)
        attention = SimpleNamespace(max_query_len=8)
        assert R.max_swap_rows(cfg(scheduler=scheduler, attention=attention)) == 128
        scheduler2 = SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=16)
        assert R.max_swap_rows(cfg(scheduler=scheduler2, attention=attention)) == 32


class TestPagedCacheView:
    def test_contiguous_layout(self):
        raw = torch.arange(2 * 4 * 3, dtype=torch.int8)  # 2 blocks x 4 tokens x 3 rows
        view = R.PagedCacheView.bind(
            raw, dtype=torch.int8, row_width=3, byte_offset=0,
            block_stride=4 * 3, num_blocks=2, block_size=4)
        assert view.cache.shape == (2, 4, 3)
        assert view.attention_block_stride == 4  # block_stride // row_bytes
        assert torch.equal(view.cache.flatten(), raw)
        assert view.attention_cache.shape == (2, 4, 3)

    def test_strided_layout(self):
        # block_stride is a whole number of rows but not whole pages (18 vs 12)
        raw = torch.arange(2 * 18, dtype=torch.int8)
        view = R.PagedCacheView.bind(
            raw, dtype=torch.int8, row_width=3, byte_offset=0,
            block_stride=18, num_blocks=2, block_size=4)
        assert view.cache.shape == (2, 4, 3)
        assert view.attention_block_stride == 18 // 3
        assert torch.equal(view.cache[0, 0], raw[:3])
        assert view.attention_cache is view.cache

    def test_alignment_errors(self):
        raw = torch.zeros(64, dtype=torch.int8)
        with pytest.raises(ValueError):
            R.PagedCacheView.bind(raw, dtype=torch.int16, row_width=2,
                                  byte_offset=1, block_stride=4, num_blocks=2,
                                  block_size=2)
        with pytest.raises(ValueError):
            R.PagedCacheView.bind(raw, dtype=torch.int8, row_width=3,
                                  byte_offset=0, block_stride=5, num_blocks=2,
                                  block_size=2)


class TestResolvedConfig:
    def _vllm(self, hisparse_config, max_query_len=7):
        return SimpleNamespace(
            attention_config=SimpleNamespace(
                hisparse_config=hisparse_config, max_query_len=max_query_len
            )
        )

    def test_none_without_hisparse_config(self):
        assert R.ResolvedHiSparseConfig.from_vllm_config(cfg(), 2048) is None

    def test_default_device_buffer(self):
        conf = R.ResolvedHiSparseConfig.from_vllm_config(
            self._vllm(SimpleNamespace(device_buffer_size=None, eager_host_mirror=True)),
            2048,
        )
        assert conf.top_k == 2048
        assert conf.max_union_rows == 7 * 2048
        assert conf.device_buffer_size == 8 * 2048
        assert conf.eager_host_mirror is True

    def test_configured_size_too_small(self):
        with pytest.raises(ValueError, match="must cover"):
            R.ResolvedHiSparseConfig.from_vllm_config(
                self._vllm(SimpleNamespace(device_buffer_size=100,
                                           eager_host_mirror=True)), 2048)

    def test_int16_limit(self):
        with pytest.raises(ValueError, match="int16"):
            R.ResolvedHiSparseConfig.from_vllm_config(
                self._vllm(SimpleNamespace(device_buffer_size=40000,
                                           eager_host_mirror=True)),
                2048, block_size=64)

    def test_misaligned_buffer_warns(self, caplog):
        with caplog.at_level("WARNING", logger="vllm_hcu.hisparse.runtime"):
            conf = R.ResolvedHiSparseConfig.from_vllm_config(
                self._vllm(SimpleNamespace(device_buffer_size=20000,
                                           eager_host_mirror=False)),
                2048, block_size=64,
            )
        assert conf.device_buffer_size == 20000
        assert any("not aligned" in rec.message for rec in caplog.records)

    def test_eager_mirror_flag(self):
        conf = R.ResolvedHiSparseConfig.from_vllm_config(
            self._vllm(SimpleNamespace(device_buffer_size=20000,
                                       eager_host_mirror=False)), 2048)
        assert conf.eager_host_mirror is False


class TestHostMemory:
    def test_invalid_size(self):
        with pytest.raises(ValueError):
            R.check_hisparse_host_memory(0)

    def test_rejects_when_ram_insufficient(self, monkeypatch):
        class _Mem:
            available = 1 * 2**30

        monkeypatch.setitem(__import__("sys").modules, "psutil",
                            SimpleNamespace(virtual_memory=lambda: _Mem))
        with pytest.raises(ValueError, match="host_pool_gib"):
            R.check_hisparse_host_memory(2 * 2**30)

    def test_accepts_small_pool(self, monkeypatch):
        class _Mem:
            available = 64 * 2**30

        monkeypatch.setitem(__import__("sys").modules, "psutil",
                            SimpleNamespace(virtual_memory=lambda: _Mem))
        R.check_hisparse_host_memory(1024)


class TestHostPoolAllocation:
    def test_exact_size_and_alignment(self):
        backing, registered, pinned = R.allocate_pinned_host_pool(10000, pin=False)
        assert backing.numel() == 10000
        assert registered.numel() % R.HOST_PAGE_SIZE == 0
        assert registered.data_ptr() % R.HOST_PAGE_SIZE == 0
        assert pinned is False

    def test_pin_failure_degrades(self, monkeypatch):
        # Exercise both pin failure paths without entering a device runtime.
        real_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            if kwargs.get("pin_memory"):
                raise RuntimeError("pinning unavailable")
            return real_empty(*args, **kwargs)

        def fail_pin(tensor):
            raise RuntimeError("registration unavailable")

        monkeypatch.setattr(torch, "empty", cpu_empty)
        monkeypatch.setattr(R.compat, "pin_tensor", fail_pin)
        backing, registered, pinned = R.allocate_pinned_host_pool(4096, pin=True)
        assert backing.numel() == 4096
        assert isinstance(pinned, bool)

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            R.allocate_pinned_host_pool(0)


class TestHostPool:
    def test_allocate_is_stable_and_released(self):
        pool = R.HiSparseHostPool()
        a = pool.allocate(8192, pin=False)
        b = pool.allocate(8192, pin=False)
        assert a is b
        with pytest.raises(ValueError):
            pool.allocate(4096, pin=False)
        pool.release()
        assert pool.backing is None
        c = pool.allocate(8192, pin=False)
        assert c.numel() == 8192

    def test_registry_lifecycle(self, monkeypatch):
        monkeypatch.setattr(R, "_host_pools", {})
        vc1 = SimpleNamespace(instance_id="engine-A")
        vc2 = SimpleNamespace(instance_id="engine-A")
        assert R.get_hisparse_host_pool(vc1, None) is R.get_hisparse_host_pool(vc2, None)
        R.drop_hisparse_host_pool(vc1)
        assert "engine-A" not in R._host_pools


class TestStaging:
    def test_staging_block_capacity(self):
        lens = torch.tensor([64, 65, 0], dtype=torch.int64)
        assert R.hisparse_staging_block_capacity(lens, 64) == 3
        with pytest.raises(ValueError):
            R.hisparse_staging_block_capacity(lens, 0)

    def test_prefill_staging_remap(self):
        bt = torch.tensor([[5, 5], [3, 0]], dtype=torch.int32)
        remapped, rows = R.hisparse_prefill_staging_remap(bt, 2)
        # ids 0,3,5 map to compact ranks 0,1,2; null stays 0
        assert torch.equal(remapped, torch.tensor([[2, 2], [1, 0]], dtype=torch.int32))
        # one row pair per id slot (numel + null) and -1 for padding slots
        assert rows.shape == (1, 10)
        assert torch.equal(rows[0, :2], torch.tensor([0, 1], dtype=torch.int32))
        assert torch.equal(rows[0, 2:4], torch.tensor([6, 7], dtype=torch.int32))
        assert torch.equal(rows[0, 4:6], torch.tensor([10, 11], dtype=torch.int32))
        assert torch.equal(rows[0, 6:], torch.full((4,), -1, dtype=torch.int32))

    def test_build_prefill_staging_plan(self):
        bt = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int32)
        seq_lens = torch.tensor([3, 1], dtype=torch.int64)
        cap = R.hisparse_staging_block_capacity(seq_lens * 2, 2)  # 2+1 = 3
        plan = R.build_hisparse_prefill_staging_plan(bt, seq_lens * 2, 2, cap)
        assert isinstance(plan, R.HiSparsePrefillStagingPlan)
        assert plan.block_table.shape == bt.shape
        assert plan.block_table.dtype == torch.int32
        assert plan.miss_mask.shape == (1, (cap + 1) * plan.block_size)
        assert plan.block_size == 2

    def test_build_plan_invalid_args(self):
        bt = torch.zeros((1, 2), dtype=torch.int32)
        with pytest.raises(ValueError):
            R.build_hisparse_prefill_staging_plan(bt, torch.tensor([1]), 0, 1)
        with pytest.raises(ValueError):
            R.build_hisparse_prefill_staging_plan(bt, torch.tensor([1]), 2, -1)


class TestDeferred:
    def test_runtime_classes_point_at_p2(self):
        for cls in (R.HiSparseRuntime, R.HiSparseIndexGroup, R.HiSparseCacheHandle):
            with pytest.raises(NotImplementedError):
                cls()
