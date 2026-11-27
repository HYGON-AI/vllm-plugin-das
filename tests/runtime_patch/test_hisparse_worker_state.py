# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the worker bookkeeping slice."""

from __future__ import annotations

import os

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_hcu.hisparse.types import SparseKVRowMirror
from vllm_hcu.hisparse.worker_state import (
    HiSparseConnectorWorker,
    SlotMappingStaging,
    WorkerTransferTracker,
    allocate_dma_descriptors,
    flatten_row_mirrors,
    select_written_row_mirrors,
)


def mirror(starts, dest, rows):
    return SparseKVRowMirror(source_starts=tuple(starts), destination_start=dest,
                             num_rows=rows)


class TestDMADescriptors:
    def test_allocation_and_views(self):
        d = allocate_dma_descriptors(8)
        assert d.src.dtype == torch.int64 and d.src.numel() == 8
        assert d.src_np.shape == (8,) and d.sizes_np.shape == (8,)
        d.src_np[0] = 123
        assert int(d.src[0]) == 123  # numpy view aliases the tensor

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            allocate_dma_descriptors(0)


class TestSlotMappingStaging:
    def test_defaults(self):
        staging = SlotMappingStaging(stream=None, event=None,
                                     slots=torch.zeros(4, dtype=torch.int64))
        assert staging.candidates == ()
        assert staging.num_tokens == 0
        assert staging.source_index == 0


class TestFlatten:
    def test_order_and_missing(self):
        m1, m2, m3 = mirror((0,), 10, 1), mirror((5,), 20, 1), mirror((9,), 30, 1)
        mirrors = {"r1": (m1, m2), "r2": (m3,)}
        assert flatten_row_mirrors(mirrors, ["r2", "r1"]) == (m3, m1, m2)
        assert flatten_row_mirrors(mirrors, None) == (m1, m2, m3)
        assert flatten_row_mirrors(mirrors, ["r3"]) == ()

    def test_empty(self):
        assert flatten_row_mirrors({}, None) == ()


class TestSelectWrittenMirrors:
    def test_single_candidate_coalesces_runs(self):
        cand = (mirror((0, 100), dest=1000, rows=5),)
        out = select_written_row_mirrors(cand, np.array([0, 1, 2]), 0)
        assert out == (mirror((0, 100), 1000, 3),)

    def test_two_candidates_split(self):
        cand = (mirror((0,), 1000, 3), mirror((3,), 2000, 2))
        out = select_written_row_mirrors(cand, np.array([0, 1, 2, 3, 4]), 0)
        assert out == (mirror((0,), 1000, 3), mirror((3,), 2000, 2))

    def test_non_contiguous_destinations_split(self):
        cand = (mirror((0,), 1000, 3), mirror((3,), 2000, 2))
        # same candidate membership is impossible with two candidates, so verify
        # that a gap in destination offsets splits the run instead:
        out = select_written_row_mirrors(cand, np.array([0, 2]), 0)
        assert out == (mirror((0,), 1000, 1), mirror((2,), 1002, 1))

    def test_negative_slots_filtered(self):
        cand = (mirror((0,), 1000, 3),)
        out = select_written_row_mirrors(cand, np.array([-1, -1]), 0)
        assert out == ()

    def test_unmappable_slots_dropped(self):
        cand = (mirror((0,), 1000, 2),)
        # slot 5 is beyond the candidate's rows -> no host destination
        out = select_written_row_mirrors(cand, np.array([0, 1, 5]), 0)
        assert out == (mirror((0,), 1000, 2),)

    def test_source_index_out_of_range(self):
        cand = (mirror((0,), 1000, 2),)
        with pytest.raises(RuntimeError):
            select_written_row_mirrors(cand, np.array([0]), 2)

    def test_no_candidates(self):
        assert select_written_row_mirrors((), np.array([0, 1]), 0) == ()

    def test_multi_group_source_index(self):
        cand = (mirror((0, 100), 1000, 3),)
        # the mirror keeps one source start per group (group0=0, group1=100)
        out = select_written_row_mirrors(cand, np.array([100, 101]), 1)
        assert out == (mirror((0, 100), 1000, 2),)


class FakeEvent:
    def __init__(self, ready: bool):
        self.ready = ready

    def query(self) -> bool:
        return self.ready


class TestTransferTracker:
    def test_enqueued_immediately(self):
        t = WorkerTransferTracker()
        t.record_transfer_completion([1, 2], FakeEvent(False))
        enq, done = t.take_transfer_updates()
        assert enq == [1, 2]
        assert done == []
        assert t.pending_events == 1

    def test_completion_drained_when_ready(self):
        t = WorkerTransferTracker()
        t.record_transfer_completion([1], FakeEvent(True))
        t.record_transfer_completion([2], FakeEvent(False))
        enq, done = t.take_transfer_updates()
        assert enq == [1, 2] and done == [1]
        assert t.pending_events == 1
        # enqueued list was drained, completed list stays
        enq2, done2 = t.take_transfer_updates()
        assert enq2 == [] and done2 == []

    def test_ready_after_poll(self):
        t = WorkerTransferTracker()
        event = FakeEvent(False)
        t.record_transfer_completion([7], event)
        assert t.take_transfer_updates() == ([7], [])
        event.ready = True
        assert t.take_transfer_updates() == ([], [7])

    def test_empty_transfer_ids_ignored(self):
        t = WorkerTransferTracker()
        t.record_transfer_completion([], FakeEvent(True))
        assert t.pending_events == 0
        assert t.take_transfer_updates() == ([], [])

    def test_host_copy_dsts_drain(self):
        t = WorkerTransferTracker()
        t.record_host_copy_dst(5)
        t.record_host_copy_dsts([6, 7])
        assert t.take_completed_host_copies() == [5, 6, 7]
        assert t.take_completed_host_copies() == []

    def test_event_without_query_is_not_completed(self):
        t = WorkerTransferTracker()
        t.record_transfer_completion([1], object())
        assert t.take_transfer_updates() == ([1], [])
        assert t.pending_events == 1


def _transfer(host_block, resident_blocks):
    return SimpleNamespace(host_block_id=host_block,
                           resident_block_ids=tuple(resident_blocks),
                           transfer_id=0)


class TestCopyHostPages:
    def _caches(self, dev="cpu"):
        host = torch.arange(8 * 4, dtype=torch.uint8).reshape(8, 4).to(dev)
        resident = torch.zeros(8, 4, dtype=torch.uint8, device=dev)
        return host, resident

    def test_copies_blocks(self):
        host, resident = self._caches()
        from vllm_hcu.hisparse.worker_state import copy_host_pages_to_resident
        copied = copy_host_pages_to_resident(host, resident,
                                             [_transfer(1, [2])],
                                             kernel_block_size=2)
        assert copied == 2
        assert torch.equal(resident[4:6], host[2:4])
        assert torch.equal(resident[:4], torch.zeros(4, 4, dtype=torch.uint8))

    def test_multi_group_source_index(self):
        host, resident = self._caches()
        from vllm_hcu.hisparse.worker_state import copy_host_pages_to_resident
        copy_host_pages_to_resident(host, resident, [_transfer(1, [3, 1])],
                                    kernel_block_size=2, resident_source_index=1)
        assert torch.equal(resident[2:4], host[2:4])

    def test_validation(self):
        from vllm_hcu.hisparse.worker_state import copy_host_pages_to_resident
        host, resident = self._caches()
        with pytest.raises(ValueError):
            copy_host_pages_to_resident(host, resident, [], kernel_block_size=0)
        with pytest.raises(ValueError):
            copy_host_pages_to_resident(host, resident,
                                        [_transfer(99, [1])], kernel_block_size=2)
        with pytest.raises(ValueError):
            copy_host_pages_to_resident(host, resident,
                                        [_transfer(1, [-1])], kernel_block_size=2)
        with pytest.raises(ValueError):
            copy_host_pages_to_resident(host[:, :2], resident,
                                        [_transfer(1, [1])], kernel_block_size=2)
        with pytest.raises(ValueError):
            copy_host_pages_to_resident(host.flatten(), resident,
                                        [_transfer(1, [1])], kernel_block_size=2)


@pytest.mark.skipif(os.environ.get("VLLM_HCU_TEST_HISPARSE_GPU") != "1",
    reason="opt in with VLLM_HCU_TEST_HISPARSE_GPU=1")
class TestCopyHostPagesGPU:
    def test_cpu_host_to_gpu_resident(self):
        from vllm_hcu.hisparse.worker_state import copy_host_pages_to_resident
        host = torch.arange(8 * 4, dtype=torch.uint8).reshape(8, 4)
        dev = torch.device("cuda", torch.cuda.current_device())
        resident = torch.zeros(8, 4, dtype=torch.uint8, device=dev)
        copied = copy_host_pages_to_resident(host, resident,
                                             [_transfer(2, [1])],
                                             kernel_block_size=2)
        assert copied == 2
        got = resident[2:4].cpu()
        assert torch.equal(got, host[4:6])


class TestDeferred:
    def test_worker_shell_points_at_p3(self):
        with pytest.raises(NotImplementedError):
            HiSparseConnectorWorker()
