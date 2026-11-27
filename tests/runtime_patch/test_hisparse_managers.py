# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the HiSparse cache-manager policies."""

from __future__ import annotations

import pytest

from vllm_hcu.hisparse import managers as M


class TestCdiv:
    def test_exact(self):
        assert M.cdiv(128, 64) == 2

    def test_round_up(self):
        assert M.cdiv(1000, 64) == 16
        assert M.cdiv(1, 64) == 1

    def test_zero_dividend(self):
        assert M.cdiv(0, 64) == 0

    def test_bad_divisor(self):
        with pytest.raises(ValueError):
            M.cdiv(1, 0)


class TestSourcePolicy:
    def test_host_blocks_cover_max_model_len(self):
        p = M.SourceManagerPolicy()
        assert p.max_allocated_blocks_per_request(721792, 64) == 11278
        assert p.steady_state_blocks(721792, 64) == 11278

    def test_source_is_prefix_cacheable_and_retains(self):
        p = M.SourceManagerPolicy()
        assert p.prefix_cacheable is True
        assert p.retains_longer_hit is True
        assert p.name == "hisparse_source"
        assert p.block_table_token_alignment == M.DEFAULT_BLOCK_TABLE_TOKEN_ALIGNMENT

    def test_validation(self):
        with pytest.raises(ValueError):
            M.SourceManagerPolicy().max_allocated_blocks_per_request(0, 64)
        with pytest.raises(ValueError):
            M.SourceManagerPolicy().max_allocated_blocks_per_request(1024, 0)
        with pytest.raises(ValueError):
            M.SourceManagerPolicy(block_table_token_alignment=0)


class TestHotPolicy:
    def test_from_device_buffer(self):
        p = M.HotManagerPolicy.from_device_buffer(device_buffer_size=4096, block_size=64)
        assert p.blocks_per_request == 64
        assert p.max_allocated_blocks_per_request(721792, 64) == 64
        assert p.steady_state_blocks(721792, 64) == 64

    def test_rounds_up(self):
        p = M.HotManagerPolicy.from_device_buffer(4097, 64)
        assert p.blocks_per_request == 65

    def test_hot_not_prefix_cacheable(self):
        p = M.HotManagerPolicy(blocks_per_request=8)
        assert p.prefix_cacheable is False
        assert p.retains_longer_hit is False
        assert p.block_table_token_alignment == 1

    def test_validation(self):
        with pytest.raises(ValueError):
            M.HotManagerPolicy(blocks_per_request=0)
        with pytest.raises(ValueError):
            M.HotManagerPolicy.from_device_buffer(0, 64)
        with pytest.raises(ValueError):
            M.HotManagerPolicy.from_device_buffer(1024, 0)


class TestResidentPolicy:
    def test_admission_needs_full_request(self):
        p = M.ResidentManagerPolicy()
        assert p.max_allocated_blocks_per_request(1024, 64) == 16

    def test_steady_state_is_active_tail(self):
        p = M.ResidentManagerPolicy()
        assert p.steady_state_blocks(1024, 64) == M.ACTIVE_TAIL_PAGES
        assert M.ACTIVE_TAIL_PAGES == 2

    def test_steady_state_never_exceeds_request(self):
        p = M.ResidentManagerPolicy()
        # a request shorter than the tail keeps only its own pages
        assert p.steady_state_blocks(64, 64) == 1

    def test_validation(self):
        with pytest.raises(ValueError):
            M.ResidentManagerPolicy(active_tail_pages=0)
        with pytest.raises(ValueError):
            M.ResidentManagerPolicy().max_allocated_blocks_per_request(-1, 64)


class TestHelpers:
    def test_build_page_policies(self):
        pols = M.build_page_manager_policies(device_buffer_size=2048, block_size=64)
        assert set(pols) == {"resident", "hot"}
        assert isinstance(pols["resident"], M.ResidentManagerPolicy)
        assert pols["hot"].blocks_per_request == 32
        assert M.POLICY_TIERS == ("source", "hot", "resident")

    def test_uniform_helper(self):
        p = M.HotManagerPolicy(blocks_per_request=5)
        assert M.max_allocated_blocks_per_request(p, 1024, 64) == 5
        with pytest.raises(TypeError):
            M.max_allocated_blocks_per_request(object(), 1024, 64)
