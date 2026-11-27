# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the ported HiSparse layout host-pool sizing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_hcu.hisparse import compat
from vllm_hcu.hisparse import layout as L
from vllm_hcu.hisparse.kv_cache_compat import (
    HiSparseLayout,
    KVCacheGroup,
    KVCacheLayerConfig,
    SparseCacheRole,
)

GiB = 2**30


class FakeSpec:
    def __init__(self, block_size=64, page_size_bytes=1024, role=None, is_mla=True,
                 num_states=1, state_content_size_bytes=384, model_version=None):
        self.block_size = block_size
        self.page_size_bytes = page_size_bytes
        self.cache_role = role
        self.is_mla = is_mla
        self.num_states = num_states
        self.state_content_size_bytes = state_content_size_bytes
        self.model_version = model_version


def make_config(host_pool_gib=1.0, max_model_len=1000, tp=4):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            get_total_num_kv_heads=lambda: 8,
        ),
        kv_transfer_config={
            "kv_connector_extra_config": {"host_pool_gib": host_pool_gib}
        },
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            nnodes_within_dp=1,
        ),
    )


def group(specs, block_size=64, host_resident=False, role=None):
    kwargs = {"host_resident": host_resident}
    if role is not None:
        kwargs["role"] = role
    return KVCacheGroup(specs, "manager", block_size, **kwargs)


class TestConstantsAndPoolBytes:
    def test_suffixes_match_compat(self):
        assert L.HISPARSE_HOT_SUFFIX == compat.HISPARSE_HOT_SUFFIX
        assert L.HISPARSE_RESIDENT_SUFFIX == compat.HISPARSE_RESIDENT_SUFFIX

    def test_host_pool_bytes(self):
        assert L.get_hisparse_host_pool_bytes(make_config(1.5)) == int(1.5 * GiB)

    def test_missing_host_pool_raises(self):
        cfg = SimpleNamespace(kv_transfer_config=None)
        with pytest.raises(ValueError):
            L.get_hisparse_host_pool_bytes(cfg)

    def test_invalid_host_pool_raises(self):
        with pytest.raises(ValueError):
            L.get_hisparse_host_pool_bytes(make_config(-1.0))

    def test_host_block_stride_per_rank(self):
        assert L.get_hisparse_host_block_stride(1024, use_shared_host_pool=False) == 1024

    def test_host_block_stride_shared_aligns(self):
        stride = L.get_hisparse_host_block_stride(1024, use_shared_host_pool=True)
        assert stride == L.SHARED_HOST_BLOCK_ALIGNMENT

    def test_host_block_stride_invalid(self):
        with pytest.raises(ValueError):
            L.get_hisparse_host_block_stride(0, use_shared_host_pool=False)


class TestPartitioning:
    def test_partition_sparse_and_indexer(self):
        src = FakeSpec(role=SparseCacheRole.SPARSE)
        idx = FakeSpec(role=SparseCacheRole.INDEXER, is_mla=True)
        sources, indexers = L._partition_hisparse_specs({"a": src, "b": idx})
        assert list(sources) == ["a"] and list(indexers) == ["b"]

    def test_partition_requires_both(self):
        with pytest.raises(ValueError):
            L._partition_hisparse_specs({"a": FakeSpec(role=SparseCacheRole.SPARSE)})

    def test_partition_rejects_dense(self):
        with pytest.raises(ValueError):
            L._partition_hisparse_specs({"a": FakeSpec()})

    def test_source_layers_include_sparse_only(self):
        sparse = FakeSpec(role=SparseCacheRole.SPARSE)
        dense = FakeSpec()
        layers = {
            "l0": KVCacheLayerConfig(manager_config="m", spec=sparse),
            "l1": KVCacheLayerConfig(manager_config="m", spec=dense),
        }
        out = L.get_hisparse_source_layers(layers)
        assert list(out) == ["l0"]

    def test_source_layers_reject_deepseek_v4(self):
        v4 = FakeSpec(role=SparseCacheRole.SPARSE, model_version="deepseek_v4")
        layers = {"l0": KVCacheLayerConfig(manager_config="m", spec=v4)}
        with pytest.raises(ValueError):
            L.get_hisparse_source_layers(layers)


class TestHostSizing:
    def test_min_host_blocks(self):
        assert L.min_host_blocks(make_config(max_model_len=1000), 64) == 18

    def test_logical_block_bytes_mla_only(self):
        source = group({"l0": FakeSpec(is_mla=True)}, host_resident=True)
        assert L.logical_host_block_bytes(make_config(), source, host_block_stride=1024) == 1024

    def test_logical_block_bytes_gqa(self):
        spec = FakeSpec(is_mla=False, num_states=2, state_content_size_bytes=100)
        source = group({"l0": spec}, host_resident=True)
        # 2 states * 8 kv heads * 100 B = 1600
        assert L.logical_host_block_bytes(make_config(), source, 1024) == 1600

    def test_size_host_pool_ok(self):
        source = group({"l0": FakeSpec(page_size_bytes=1024)}, host_resident=True)
        sizing = L.size_host_pool(make_config(host_pool_gib=1.0), source, host_budget=GiB)
        assert sizing.host_num_blocks == GiB // 1024
        assert sizing.host_block_stride == 1024
        assert sizing.shared_host_pool is False
        assert sizing.logical_block_bytes == 1024

    def test_size_host_pool_too_small(self):
        source = group({"l0": FakeSpec(page_size_bytes=1024)}, host_resident=True)
        with pytest.raises(ValueError, match="increase host_pool_gib"):
            L.size_host_pool(make_config(host_pool_gib=0.001), source, host_budget=10 * 1024)

    def test_size_host_pool_zero_budget(self):
        source = group({"l0": FakeSpec()}, host_resident=True)
        with pytest.raises(ValueError):
            L.size_host_pool(make_config(), source, host_budget=0)

    def test_shared_pool_disabled_on_hcu(self):
        # HCU: compat.host_registration_ranges() is None -> never shared.
        assert compat.host_registration_ranges() is None
        assert L.use_shared_hisparse_host_pool(make_config()) is False


class TestCreateLayout:
    def test_single_host_group(self):
        host = group({"src": FakeSpec(page_size_bytes=1024)}, host_resident=True)
        dev = group({"idx": FakeSpec(page_size_bytes=512, role=SparseCacheRole.INDEXER)})
        out = L.create_hisparse_layout(make_config(), [host, dev], host_budget=GiB)
        assert isinstance(out, HiSparseLayout)
        assert out.source_group is host
        assert out.device_groups == [dev]
        assert out.host_num_blocks == GiB // 1024
        assert out.host_block_stride == 1024
        assert out.shared_host_pool is False

    def test_requires_exactly_one_host_group(self):
        dev = group({"idx": FakeSpec()})
        with pytest.raises(ValueError):
            L.create_hisparse_layout(make_config(), [dev], host_budget=GiB)
        host = group({"src": FakeSpec()}, host_resident=True)
        with pytest.raises(ValueError):
            L.create_hisparse_layout(make_config(), [host, host], host_budget=GiB)


class TestUnavailableSteps:
    def test_group_assembly_points_at_p1(self):
        with pytest.raises(L.HisparseLayoutUnavailable):
            L.get_hisparse_kv_cache_groups(None, None)
        with pytest.raises(L.HisparseLayoutUnavailable):
            L.get_hisparse_page_layer_configs(None, None)
        with pytest.raises(L.HisparseLayoutUnavailable):
            L.get_hisparse_kv_cache_config(None, None, 0, 0)
        assert issubclass(L.HisparseLayoutUnavailable, NotImplementedError)
