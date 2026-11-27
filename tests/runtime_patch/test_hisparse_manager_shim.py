# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests for the HiSparse manager shim layer."""

from __future__ import annotations

import pytest

from vllm.v1.kv_cache_interface import KVCacheGroupSpec

from vllm_hcu.hisparse import hot_page, manager_shim
from vllm_hcu.hisparse.hot_page import HiSparseHotPageSpec
from vllm_hcu.hisparse.manager_shim import (
    HiSparseCacheGroup,
    HiSparseManagerConfig,
    HiSparseManagerParams,
    build_manager,
    manager_ctor_kwargs,
    shim_group_spec_fields,
)


class _FakeBlockPool:
    null_block = object()
    num_blocks = 8


def _group_spec() -> KVCacheGroupSpec:
    return KVCacheGroupSpec(
        layer_names=["layer.0", "layer.1"],
        kv_cache_spec=HiSparseHotPageSpec(block_size=64, page_bytes=8448),
        is_eagle_group=False,
        enable_kv_transfer=True,
    )


class TestShimParams:
    def test_params_from_spec(self):
        params = HiSparseManagerParams.from_spec(
            HiSparseHotPageSpec(block_size=64, page_bytes=8448, head_count=16)
        )
        assert params.block_size == 64
        assert params.page_bytes == 8448
        assert params.head_count == 16


class TestCacheGroupShim:
    def test_from_group_spec(self):
        group = HiSparseCacheGroup.from_group_spec(_group_spec(), host_resident=True)
        assert group.layer_names == ("layer.0", "layer.1")
        assert group.host_resident is True
        assert group.enable_kv_transfer is True
        config = group.manager_config()
        assert isinstance(config, HiSparseManagerConfig)
        assert config.params.block_size == 64
        assert config.layer_names == ("layer.0", "layer.1")

    def test_host_sizing_is_not_guessed(self):
        group = HiSparseCacheGroup.from_group_spec(_group_spec())
        with pytest.raises(NotImplementedError):
            group.max_allocated_blocks_per_request(vllm_config=None)

    def test_group_spec_fields_helper(self):
        fields = shim_group_spec_fields(_group_spec())
        assert set(fields) >= {"layer_names", "kv_cache_spec"}


class TestManagerConstruction:
    def test_ctor_kwargs(self):
        group = HiSparseCacheGroup.from_group_spec(_group_spec())
        kwargs = manager_ctor_kwargs(
            group,
            block_pool=_FakeBlockPool(),
            kv_cache_group_id=2,
            scheduler_block_size=64,
        )
        assert kwargs["kv_cache_group_id"] == 2
        assert kwargs["scheduler_block_size"] == 64
        assert kwargs["enable_caching"] is False

    def test_build_registered_hot_manager(self):
        hot_page.register_hot_page_spec()
        group = HiSparseCacheGroup.from_group_spec(
            _group_spec(), manager_cls=hot_page.HiSparseHotManager
        )
        manager = build_manager(group, block_pool=_FakeBlockPool())
        assert isinstance(manager, hot_page.HiSparseHotManager)

    def test_build_without_manager_class_fails(self):
        group = HiSparseCacheGroup.from_group_spec(_group_spec())
        with pytest.raises(ValueError):
            build_manager(group, block_pool=_FakeBlockPool())
