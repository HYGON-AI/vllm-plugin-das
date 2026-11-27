# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the ported HiSparse binding decision logic."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_hcu.hisparse import binding as B
from vllm_hcu.hisparse.kv_cache_compat import (
    KVCacheLayerConfig,
    SparseCacheRole,
)
from vllm_hcu.hisparse.layout import HisparseLayoutUnavailable


class FakeSpec:
    def __init__(self, block_size=16, role=None, is_mla=False, is_mamba=False,
                 page_size_bytes=1024):
        self.block_size = block_size
        self.cache_role = role
        self.is_mla = is_mla
        self.is_mamba = is_mamba
        self.page_size_bytes = page_size_bytes

    def copy_with_new_block_size(self, block_size):
        return FakeSpec(block_size=block_size, role=self.cache_role, is_mla=self.is_mla,
                        is_mamba=self.is_mamba, page_size_bytes=self.page_size_bytes)


class FakeBackend:
    def __init__(self, sizes):
        self.sizes = sizes

    def get_supported_kernel_block_sizes(self, spec):
        return list(self.sizes)


def layer(spec, manager_config="m", is_draft=False):
    return KVCacheLayerConfig(manager_config=manager_config, spec=spec, is_draft=is_draft)


class FakeAttnLayer:
    def __init__(self, sizes=(16, 32, 64)):
        self.backend = FakeBackend(sizes)

    def get_attn_backend(self):
        return self.backend


class FakeMambaLayer:
    def __init__(self, new_block_size=48):
        self.new_block_size = new_block_size

    def get_kv_cache_config(self, vllm_config):
        return layer(FakeSpec(block_size=self.new_block_size, is_mamba=True))


class TestKernelBlockSize:
    def test_intersection_and_multiple_filter(self):
        backends = [FakeBackend({16, 32, 64}), FakeBackend({16, 64, 128})]
        specs = [FakeSpec(), FakeSpec()]
        assert B.largest_exact_kernel_block_size(16, backends, specs) == 64

    def test_defaults_to_block_size(self):
        backends = [FakeBackend(set())]
        assert B.largest_exact_kernel_block_size(32, backends, [FakeSpec()]) == 32

    def test_ignores_non_int_sizes(self):
        backends = [FakeBackend({64, "x"})]  # type: ignore[arg-type]
        assert B.largest_exact_kernel_block_size(16, backends, [FakeSpec()]) == 64

    def test_is_mamba_spec_duck_typing(self):
        assert B.is_mamba_spec(FakeSpec(is_mamba=True))
        assert not B.is_mamba_spec(FakeSpec())


class TestFitMambaBlocks:
    def _cfg(self, block_size=64, mamba_block_size=64, prefix_caching=True):
        return SimpleNamespace(
            cache_config=SimpleNamespace(
                block_size=block_size,
                mamba_block_size=mamba_block_size,
                enable_prefix_caching=prefix_caching,
            )
        )

    def test_no_mamba_noop(self):
        layers = {"a": layer(FakeSpec())}
        out = B.fit_mamba_blocks_to_attention(self._cfg(), layers, {})
        assert out is layers

    def test_prefix_caching_off_noop(self):
        layers = {"a": layer(FakeSpec()), "m": layer(FakeSpec(is_mamba=True))}
        out = B.fit_mamba_blocks_to_attention(self._cfg(prefix_caching=False), layers, {})
        assert out is layers

    def test_no_attention_sizes_noop(self):
        layers = {"m": layer(FakeSpec(is_mamba=True))}
        out = B.fit_mamba_blocks_to_attention(self._cfg(), layers, {})
        assert out is layers

    def test_shrinks_mamba_block_to_divisor_of_lcm(self):
        # attention blocks 32 and 48 -> lcm 96, gcd 16; cache block 64
        layers = {
            "a0": layer(FakeSpec(block_size=32)),
            "a1": layer(FakeSpec(block_size=48)),
            "m0": layer(FakeSpec(block_size=64, is_mamba=True)),
        }
        cfg = self._cfg(block_size=64, mamba_block_size=64)
        out = B.fit_mamba_blocks_to_attention(cfg, layers, {"m0": FakeMambaLayer(48)})
        assert cfg.cache_config.mamba_block_size == 48
        assert out["m0"].spec.block_size == 48
        assert out["m0"].spec.is_mamba is True
        assert out["a0"].spec.block_size == 32

    def test_keep_when_already_largest_divisor(self):
        layers = {
            "a0": layer(FakeSpec(block_size=32)),
            "m0": layer(FakeSpec(block_size=64, is_mamba=True)),
        }
        cfg = self._cfg(block_size=64, mamba_block_size=32)
        out = B.fit_mamba_blocks_to_attention(cfg, layers, {"m0": FakeMambaLayer()})
        # largest divisor <= min(64, 32) is 32 -> equals current -> unchanged object
        assert cfg.cache_config.mamba_block_size == 32
        assert out is layers

    def test_mamba_layer_without_config_raises(self):
        layers = {"a0": layer(FakeSpec(block_size=32)),
                  "m0": layer(FakeSpec(block_size=64, is_mamba=True))}
        cfg = self._cfg(block_size=64, mamba_block_size=64)
        with pytest.raises(ValueError):
            B.fit_mamba_blocks_to_attention(cfg, layers, {"m0": SimpleNamespace(
                get_kv_cache_config=lambda _c: None)})


class TestResolveSpecs:
    def test_no_sparse_layers_returns_input(self):
        layers = {"dense": layer(FakeSpec())}
        out = B.resolve_hisparse_specs(SimpleNamespace(), layers, {})
        assert out is layers

    def test_mixed_block_sizes_rejected(self):
        layers = {
            "s0": layer(FakeSpec(block_size=16, role=SparseCacheRole.SPARSE)),
            "s1": layer(FakeSpec(block_size=32, role=SparseCacheRole.SPARSE)),
        }
        with pytest.raises(ValueError, match="one scheduler block size"):
            B.resolve_hisparse_specs(SimpleNamespace(), layers, {})

    def test_missing_backend_rejected(self):
        layers = {"s0": layer(FakeSpec(block_size=16, role=SparseCacheRole.SPARSE))}
        with pytest.raises(ValueError, match="attention backend"):
            B.resolve_hisparse_specs(SimpleNamespace(), layers, {})

    def test_resolves_then_points_at_manager_gap(self):
        layers = {
            "s0": layer(FakeSpec(block_size=16, role=SparseCacheRole.SPARSE)),
            "i0": layer(FakeSpec(block_size=16, role=SparseCacheRole.INDEXER, is_mla=True)),
        }
        attn = {"s0": FakeAttnLayer((16, 32, 64)), "i0": FakeAttnLayer((16, 32, 64))}
        with pytest.raises(HisparseLayoutUnavailable, match="indexer"):
            B.resolve_hisparse_specs(SimpleNamespace(), layers, attn)

    def test_select_common_block_size_fallback(self):
        assert B._select_common_block_size(16, [object()], [FakeSpec()]) == 16

    def test_select_common_block_size_no_candidate(self):
        with pytest.raises(ValueError):
            B._select_common_block_size(16, [FakeBackend({5})], [FakeSpec()])


class TestUnavailable:
    def test_allocation_steps_point_at_later_phases(self):
        with pytest.raises(NotImplementedError):
            B.allocate_hisparse_kv_caches(None, None, None, None, None)
        with pytest.raises(NotImplementedError):
            B.init_hisparse_kv_cache(None, None, None, None, None, None)
