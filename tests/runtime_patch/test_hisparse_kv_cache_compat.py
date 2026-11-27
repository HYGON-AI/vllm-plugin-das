# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the vendored KV-cache layout primitives."""

from __future__ import annotations

import math

import pytest

from vllm_hcu.hisparse import kv_cache_compat as c


class _FakeSpec:
    """Duck-typed stand-in for an attention spec (no torch needed)."""

    def __init__(self, block_size=16, num_heads=8, state_bytes=64, role=None,
                 dcp_sharded=False):
        self.block_size = block_size
        self.num_heads = num_heads
        self.state_content_size_bytes = state_bytes
        self.page_size_bytes = block_size * num_heads * state_bytes
        self.cache_role = role
        self.dcp_sharded = dcp_sharded

    def get_num_kernel_states(self, kernel_block_size):
        return kernel_block_size // self.block_size if kernel_block_size < self.block_size else 1


class TestKVCacheLayout:
    def test_layer_compact_and_block_compact(self):
        assert c.KVCacheLayout.LBHNC.is_layer_compact
        assert c.KVCacheLayout.LBHNC.is_block_compact
        assert c.KVCacheLayout.LBHNC.is_block_contiguous
        assert not c.KVCacheLayout.BLHNC.is_layer_compact
        assert c.KVCacheLayout.BLHNC.is_block_outermost

    def test_layer_view_order_drops_layer_axis(self):
        assert c.KVCacheLayout.LBHNC.layer_view_order == (0, 1, 2, 3)
        assert c.KVCacheLayout.LBNHC.layer_view_order == (0, 2, 1, 3)

    def test_shifted_layouts(self):
        assert c.KVCacheLayout.LBNHC.is_block_contiguous is False
        assert c.KVCacheLayout.LBNHC.is_block_compact is True


class TestPageSpecs:
    def test_hisparse_page_spec(self):
        spec = c.HiSparsePageSpec(block_size=64, page_size=335616)
        assert spec.page_size_bytes == 335616
        assert spec.has_layer_views is False
        assert spec.get_block_stride_alignment() == 1

    def test_hot_page_spec_row_alignment(self):
        spec = c.HiSparseHotPageSpec(block_size=64, page_size=335616)
        assert spec.get_block_stride_alignment() == 335616 // 64

    def test_copy_with_new_block_size(self):
        spec = c.HiSparsePageSpec(block_size=64, page_size=1024)
        other = spec.copy_with_new_block_size(16)
        assert other.block_size == 16 and other.page_size == 1024


class TestBlockTableWidth:
    def test_alignment_128(self):
        assert c.get_block_table_width(1, 64) == 2   # 128 tok / 64 = 2 blocks
        assert c.get_block_table_width(3, 64) == 4
        assert c.get_block_table_width(11250, 64) == 11250  # already aligned

    def test_no_alignment(self):
        assert c.get_block_table_width(7, 64, token_alignment=None) == 7

    def test_invalid_alignment(self):
        with pytest.raises(ValueError):
            c.get_block_table_width(1, 64, token_alignment=0)


class TestShapeAndStrides:
    def test_shape_bytes(self):
        spec = _FakeSpec(block_size=16, num_heads=8, state_bytes=64)
        assert c.compute_layer_kv_cache_shape_bytes(spec, 4) == (4, 8, 1, 64)

    def test_kernel_block_split(self):
        spec = _FakeSpec(block_size=16, num_heads=8, state_bytes=64)
        spec.get_num_kernel_states = lambda kbs: spec.block_size // kbs
        assert c.compute_layer_kv_cache_shape_bytes(spec, 2, kernel_block_size=8) == (
            4, 8, 2, 64)

    def test_bad_kernel_block_size(self):
        spec = _FakeSpec(block_size=16)
        with pytest.raises(ValueError):
            c.compute_layer_kv_cache_shape_bytes(spec, 1, kernel_block_size=3)

    def test_layer_compact_strides(self):
        spec = _FakeSpec(block_size=16, num_heads=8, state_bytes=64)
        strides = c.compute_layout_strides(spec, num_blocks=4, num_layers=2,
                                           layout=c.KVCacheLayout.LBHNC)
        # innermost C stride 1, then N, H, B, L
        assert strides == (4 * 8 * 1 * 64, 8 * 1 * 64, 1 * 64, 64, 1)

    def test_block_outermost_strides(self):
        spec = _FakeSpec(block_size=16, num_heads=8, state_bytes=64)
        strides = c.compute_layout_strides(spec, num_blocks=4, num_layers=2,
                                           layout=c.KVCacheLayout.BLHNC)
        # physical order [B, L, H, N, C] -> L stride is page bytes, B stride is L*page
        page = 8 * 1 * 64
        assert strides[0] == page          # L
        assert strides[1] == 2 * page      # B
        assert strides[2:] == (64, 64, 1)  # H, N, C

    def test_fixed_strides_respected(self):
        spec = _FakeSpec()
        strides = c.compute_layout_strides(
            spec, 4, 2, c.KVCacheLayout.LBHNC,
            fixed_strides=(10**6, 10**4, None, None, None))
        assert strides[0] == 10**6 and strides[1] == 10**4

    def test_bad_fixed_strides(self):
        spec = _FakeSpec()
        with pytest.raises(ValueError):
            c.compute_layout_strides(spec, 1, 1, c.KVCacheLayout.LBHNC,
                                     fixed_strides=(0, None, None, None, None))


class TestGroup:
    def _layer(self, spec, manager="m", is_draft=False):
        return c.KVCacheLayerConfig(manager_config=manager, spec=spec, is_draft=is_draft)

    def test_page_size_sums_layers(self):
        a, b = _FakeSpec(), _FakeSpec()
        group = c.KVCacheGroup({"l0": a, "l1": b}, "m", 16)
        assert group.page_size_bytes == a.page_size_bytes + b.page_size_bytes
        assert group.layer_names == ["l0", "l1"]

    def test_from_layers(self):
        spec = _FakeSpec()
        group = c.KVCacheGroup.from_layers({"l0": self._layer(spec), "l1": self._layer(spec)},
                                           role=c.KVCacheGroupRole.HISPARSE_INDEXER)
        assert group.block_size == 16
        assert group.role is c.KVCacheGroupRole.HISPARSE_INDEXER
        assert group.dcp_sharded is False

    def test_from_layers_rejects_mixed_policy(self):
        with pytest.raises(ValueError):
            c.KVCacheGroup.from_layers({"l0": self._layer(_FakeSpec(), "m1"),
                                        "l1": self._layer(_FakeSpec(), "m2")})

    def test_from_layers_rejects_empty(self):
        with pytest.raises(ValueError):
            c.KVCacheGroup.from_layers({})

    def test_manager_dependent_methods_point_at_p1(self):
        group = c.KVCacheGroup({"l0": _FakeSpec()}, "m", 16)
        with pytest.raises(NotImplementedError):
            group.max_allocated_blocks_per_request(None)

    def test_distinct_specs(self):
        spec = _FakeSpec()
        group = c.KVCacheGroup({"l0": spec, "l1": spec}, "m", 16)
        assert group.distinct_specs == (spec,)


class TestTensorAndLayout:
    def test_tensor(self):
        t = c.KVCacheTensor(size=1024, layers=["a", "b"], layer_stride=256,
                            block_stride=16)
        assert t.offset == 0 and t.host_resident is False

    def test_tensor_validation(self):
        with pytest.raises(ValueError):
            c.KVCacheTensor(size=0, layers=[], layer_stride=1, block_stride=1)

    def test_hisparse_layout_dataclass(self):
        src = c.KVCacheGroup({"l0": _FakeSpec()}, "m", 16)
        dev = c.KVCacheGroup({"l1": _FakeSpec()}, "m", 16)
        layout = c.HiSparseLayout(src, [dev], host_num_blocks=8,
                                  host_block_stride=1024, shared_host_pool=False)
        assert layout.device_groups == [dev]
        assert layout.shared_host_pool is False

    def test_is_sparse_spec(self):
        assert c._is_sparse_spec(_FakeSpec(role=c.SparseCacheRole.SPARSE))
        assert not c._is_sparse_spec(_FakeSpec())
