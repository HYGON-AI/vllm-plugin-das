# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""GPU-tagged tests for the ported HiSparse runtime helpers.

Opt in explicitly with VLLM_HCU_TEST_HISPARSE_GPU=1.  These exercise the paths
that only make sense on a real device: as-strided paged views over device
tensors, the staging remap on the device, the residency shared-memory ceiling
against the real block limit, and the host-pool pin attempt on a GPU node.
"""

from __future__ import annotations

import os

from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse import runtime as R

pytestmark = pytest.mark.skipif(
    os.environ.get("VLLM_HCU_TEST_HISPARSE_GPU") != "1",
    reason="opt in with VLLM_HCU_TEST_HISPARSE_GPU=1"
)


def _dev() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


class TestPagedCacheViewGPU:
    def test_contiguous_matches_cpu(self):
        raw_cpu = torch.arange(2 * 4 * 3, dtype=torch.int8)
        raw_gpu = raw_cpu.to(_dev())
        view = R.PagedCacheView.bind(
            raw_gpu, dtype=torch.int8, row_width=3, byte_offset=0,
            block_stride=12, num_blocks=2, block_size=4)
        assert view.cache.device.type == "cuda"
        assert torch.equal(view.cache.cpu(), raw_cpu.view(2, 4, 3))

    def test_strided_matches_cpu(self):
        raw_cpu = torch.arange(2 * 18, dtype=torch.int8)
        raw_gpu = raw_cpu.to(_dev())
        view = R.PagedCacheView.bind(
            raw_gpu, dtype=torch.int8, row_width=3, byte_offset=0,
            block_stride=18, num_blocks=2, block_size=4)
        assert torch.equal(view.cache.cpu(), raw_cpu.view(2, 18 // 3, 3)[:, :4, :])


class TestStagingGPU:
    def test_remap_matches_cpu(self):
        bt = torch.tensor([[5, 5], [3, 0]], dtype=torch.int32)
        cpu_bt, cpu_rows = R.hisparse_prefill_staging_remap(bt, 2)
        gpu_bt, gpu_rows = R.hisparse_prefill_staging_remap(bt.to(_dev()), 2)
        assert torch.equal(cpu_bt, gpu_bt.cpu())
        assert torch.equal(cpu_rows, gpu_rows.cpu())

    def test_plan_shapes_on_device(self):
        bt = torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.int32, device=_dev())
        seq_lens = torch.tensor([6, 2], dtype=torch.int64, device=_dev())
        cap = R.hisparse_staging_block_capacity(seq_lens.cpu(), 2)
        plan = R.build_hisparse_prefill_staging_plan(bt, seq_lens, 2, cap)
        assert plan.block_table.device.type == "cuda"
        assert plan.block_table.shape == bt.shape
        assert plan.miss_mask.shape == (1, (cap + 1) * 2)
        assert set(plan.miss_mask.unique().tolist()) <= {0, 1}


class TestResidencySharedMemory:
    def test_small_buffer_fits(self):
        conf = R.ResolvedHiSparseConfig(top_k=2048, device_buffer_size=4096,
                                        max_union_rows=2048)
        R.check_residency_shared_memory(_dev(), conf)  # must not raise

    def test_int16_max_buffer_rejected(self):
        conf = R.ResolvedHiSparseConfig(top_k=2048, device_buffer_size=32768,
                                        max_union_rows=2048 * 7)
        required = R.residency_shared_memory_bytes(conf)
        assert required > 64 * 1024  # 4*(2*14337+3*1024+7)+65536
        with pytest.raises(ValueError, match="shared memory"):
            R.check_residency_shared_memory(_dev(), conf)

    def test_explicit_device_index_accepted(self):
        conf = R.ResolvedHiSparseConfig(top_k=128, device_buffer_size=1024,
                                        max_union_rows=896)
        R.check_residency_shared_memory(torch.device("cuda", 0), conf)


class TestHostPoolOnGPUNode:
    def test_pin_attempt_reports_state(self):
        backing, registered, pinned = R.allocate_pinned_host_pool(1 << 20)
        assert backing.numel() == 1 << 20
        assert isinstance(pinned, bool)
        # On a node where pinning is available the flag must mean what it says.
        assert pinned == bool(getattr(backing, "is_pinned", lambda: False)())

    def test_pool_allocate_on_gpu_node(self):
        pool = R.HiSparseHostPool()
        buf = pool.allocate(1 << 20)
        assert buf.numel() == 1 << 20
        assert pool.registered is not None
        pool.release()
        assert pool.registered is None

    def test_real_host_memory_gate(self):
        R.check_hisparse_host_memory(1 << 20)  # 1 MiB is always available
