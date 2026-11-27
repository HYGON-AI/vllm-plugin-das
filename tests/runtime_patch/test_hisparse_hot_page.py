# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests for the HiSparse hot-page spec/manager scaffold."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm.v1.core.single_type_kv_cache_manager import get_manager_for_kv_cache_spec
from vllm.v1.kv_cache_interface import KVCacheSpecRegistry

from vllm_hcu.hisparse import hot_page
from vllm_hcu.hisparse.hot_page import (
    HiSparseHotManager,
    HiSparseHotPageSpec,
    register_hot_page_spec,
)


class _FakeBlockPool:
    """Minimal stand-in for BlockPool used by the manager __init__."""

    def __init__(self, num_blocks: int = 4):
        self.num_blocks = num_blocks
        self.blocks = [SimpleNamespace(block_id=i) for i in range(num_blocks)]
        self.free_block_queue = list(self.blocks)
        self.empty_block = SimpleNamespace(block_id=num_blocks)
        self.null_block = SimpleNamespace(block_id=-1)

    def get_num_free_blocks(self) -> int:
        return len(self.free_block_queue)


class TestHotPageSpec:
    def test_spec_properties(self):
        spec = HiSparseHotPageSpec(
            block_size=64, page_bytes=8448, head_count=16, block_stride_alignment=16
        )
        assert spec.page_size_bytes == 8448
        assert spec.state_content_size_bytes == 8448
        assert spec.num_heads == 16
        assert spec.tokens_per_state == 64
        assert spec.prefix_cacheable is False
        assert spec.block_stride_alignment == 16

    def test_spec_max_memory_is_zero(self):
        spec = HiSparseHotPageSpec(block_size=64, page_bytes=8448)
        assert spec.max_memory_usage_bytes(None) == 0

    def test_copy_with_new_block_size(self):
        spec = HiSparseHotPageSpec(block_size=64, page_bytes=8448)
        bigger = spec.copy_with_new_block_size(128)
        assert bigger.block_size == 128
        assert bigger.page_bytes == 8448


class TestHotPageRegistration:
    def test_register_is_idempotent(self):
        register_hot_page_spec()
        register_hot_page_spec()
        assert hot_page.is_registered()

    def test_registry_resolves_manager_class(self):
        register_hot_page_spec()
        assert (
            KVCacheSpecRegistry.get_manager_class(HiSparseHotPageSpec(block_size=64))
            is HiSparseHotManager
        )

    def test_manager_selected_by_factory(self):
        register_hot_page_spec()
        spec = HiSparseHotPageSpec(block_size=64, page_bytes=8448)
        manager = get_manager_for_kv_cache_spec(
            spec,
            max_in_flight_tokens=8,
            max_model_len=1024,
            block_pool=_FakeBlockPool(),
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=64,
        )
        assert isinstance(manager, HiSparseHotManager)


class TestHotPageManager:
    def test_prefix_lookup_misses(self):
        blocks, length = HiSparseHotManager.find_longest_cache_hit(
            block_hashes=[],
            max_length=1024,
            kv_cache_group_ids=[0, 1],
            block_pool=None,
            block_size=64,
        )
        assert length == 0
        assert blocks == ([], [])

    def test_common_prefix_empty(self):
        spec = HiSparseHotPageSpec(block_size=64, page_bytes=8448)
        manager = HiSparseHotManager(
            spec,
            _FakeBlockPool(),
            False,
            0,
            64,
        )
        assert manager.get_num_common_prefix_blocks(["req-1"]) == []

    def test_device_lease_allocation_fails_loudly(self):
        spec = HiSparseHotPageSpec(block_size=64, page_bytes=8448)
        manager = HiSparseHotManager(spec, _FakeBlockPool(), False, 0, 64)
        with pytest.raises(NotImplementedError):
            manager.allocate_new_blocks("req-1", 64)
