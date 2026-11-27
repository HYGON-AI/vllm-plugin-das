# SPDX-License-Identifier: Apache-2.0
"""Explicit top-k, running-step gates and CPU completion ordering."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.submission import (
    Admitted, Deferred, CompletionTopology, CPUFakeCompleter, TopKSubmission, TopKSubmitter,
)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def coordinator(groups=1, workers=1, capacity=2, resident=()):
    c = HiSparseCoordinator(block_size=2, resident_capacity=capacity, host_capacity=8,
                            num_resident_groups=groups, num_workers=workers)
    c.register_request('a', 4, resident_pages=resident)
    c.register_request('b', 4)
    return c


def payload(c, rids=('a',), positions=None, reqs=None):
    positions = torch.tensor([[0]]) if positions is None else positions
    reqs = torch.zeros(positions.shape[0], dtype=torch.int64) if reqs is None else reqs
    tables = []
    for group in range(c.num_resident_groups):
        table = torch.zeros((len(rids), 4), dtype=torch.int32)
        for row, rid in enumerate(rids):
            for page, rec in c.planners[rid].tracker.pages.items():
                if rec.state is PageState.RESIDENT:
                    table[row, page] = c.manager.resident_groups[group].page_to_slot[rid, page]
        tables.append(table)
    return TopKSubmission.build(rids, positions, reqs, tuple(tables), block_size=2)


def test_batched_submission_contains_per_group_rows_and_counts_and_snapshots():
    indices = torch.tensor([[0, 1, -1], [4, 5, 0], [2, -1, 3]], dtype=torch.int32)
    reqs = torch.tensor([1, 0, 1])
    tables = (torch.tensor([[1, 0, 2], [3, 4, 0]]), torch.tensor([[2, 0, 3], [4, 1, 0]]))
    step = TopKSubmission.build(iter(['a', 'b']), indices, reqs, tables, block_size=2,
                                block_stride_rows=(3, 4), seq_lens=torch.tensor([6, 4]))
    assert step.device_row_ids[0].tolist() == [[9, 10, -1], [6, 7, 3], [12, -1, 13]]
    assert step.device_row_ids[1].tolist() == [[16, 17, -1], [12, 13, 8], [4, -1, 5]]
    assert all(counts.tolist() == [2, 3, 2] for counts in step.valid_counts)
    indices.fill_(-1)
    reqs.fill_(0)
    tables[0].zero_()
    step.validate()
    assert step.request_ids == ('a', 'b')


@pytest.mark.parametrize('bad', ['duplicate', 'request_index', 'float', 'bounds', 'table', 'stride', 'lengths', 'groups'])
def test_submission_validation(bad):
    rids, ids, reqs, table, strides, lengths = ['a'], torch.tensor([[0]]), torch.tensor([0]), torch.tensor([[1]]), 2, None
    if bad == 'duplicate':
        rids = ['a', 'a']
    elif bad == 'request_index':
        reqs = torch.tensor([9])
    elif bad == 'float':
        ids = ids.float()
    elif bad == 'bounds':
        ids = torch.tensor([[2]])
    elif bad == 'table':
        table = torch.tensor([[-1]])
    elif bad == 'stride':
        strides = 1
    elif bad == 'lengths':
        lengths = torch.tensor([0])
    elif bad == 'groups':
        table = ()
    with pytest.raises(ValueError):
        TopKSubmission.build(rids, ids, reqs, table, block_size=2,
                              block_stride_rows=strides, seq_lens=lengths)


def test_precomputed_device_rows_counts_and_dtypes_are_checked():
    c = coordinator(resident=(0,))
    good = payload(c)
    for bad in (replace(good, device_row_ids=(good.device_row_ids[0] + 1,)),
                replace(good, valid_counts=(torch.tensor([0], dtype=torch.int32),)),
                replace(good, valid_counts=(good.valid_counts[0].long(),))):
        with pytest.raises(ValueError, match='disagree'):
            TopKSubmitter(c).submit(bad)
    assert not c.planners['a'].leases.pinned_ids()


def test_cuda_placement_rejected_before_tensor_operations():
    class CUDAPlacement:
        device = SimpleNamespace(type='cuda')

        def __getattr__(self, name):
            raise AssertionError('must reject placement before inspecting tensors')

    with pytest.raises(NotImplementedError, match='CUDA paging'):
        TopKSubmission.build(['a'], CUDAPlacement(), torch.tensor([0]), torch.tensor([[1]]), block_size=2)
    with pytest.raises(NotImplementedError, match='CUDA paging'):
        TopKSubmission.build(['a'], torch.tensor([[0]]), torch.tensor([0]), CUDAPlacement(), block_size=2)


def test_admit_finish_leases_and_reject_overlapping_running_step():
    c = coordinator(resident=(0,))
    submitter = TopKSubmitter(c)
    admitted = submitter.submit(payload(c))
    assert isinstance(admitted, Admitted) and admitted.can_schedule
    assert c.planners['a'].leases.pin_count(0) == 1
    step = c.step
    second = submitter.submit(payload(c))
    assert isinstance(second, Deferred) and second.reason == 'request_running'
    assert c.step == step and c.planners['a'].leases.pin_count(0) == 1
    stats = submitter.finish(admitted)
    assert stats['released_pages'] == 1 and not admitted.can_schedule
    assert submitter.finish(admitted) == stats
    assert not c.planners['a'].leases.pinned_ids()


def test_existing_blocked_request_is_not_admitted_or_replanned():
    c = coordinator()
    c.plan_step({'a': [0]})
    submitter = TopKSubmitter(c)
    step = c.step
    pending = dict(c.outstanding_transfers)
    result = submitter.submit(payload(c))
    assert isinstance(result, Deferred) and not result.can_schedule
    assert result.reason == 'transfers_pending'
    assert c.step == step and c.outstanding_transfers == pending


def test_blocked_request_does_not_block_another_request():
    c = coordinator()
    c.plan_step({'a': [0]})
    for tid in list(c.outstanding_transfers):
        c.complete_transfer(tid)
    c.plan_step({'b': [0]})
    submitter = TopKSubmitter(c)
    admitted = submitter.submit(payload(c))
    assert isinstance(admitted, Admitted)
    assert c.planners['b'].pending  # b remains in flight, independent of a
    submitter.finish(admitted)


def test_all_groups_and_workers_complete_before_residency_changes():
    c = coordinator(groups=2, workers=2)
    submitter = TopKSubmitter(c)
    deferred = submitter.submit(payload(c))
    assert isinstance(deferred, Deferred) and deferred.reason == 'blocked_pages'
    transfer, = deferred.metadata.command.page_transfers
    tid = transfer.transfer_id
    for group, worker in [(1, 1), (0, 0), (0, 1)]:
        assert not submitter.completer.complete(tid, 'a', group, worker)
        assert c.planners['a'].tracker.pages[0].state is PageState.RESTORING
        assert c.planners['a'].leases.is_pinned(0)
    assert not submitter.completer.complete(tid, 'a', 0, 0)  # duplicate cannot advance
    assert submitter.completer.complete(tid, 'a', 1, 0)
    assert c.planners['a'].tracker.pages[0].state is PageState.RESIDENT
    assert not c.planners['a'].leases.is_pinned(0)
    assert not submitter.completer.complete(tid, 'a', 1, 0)
    assert submitter.topology.pending_for('a') == ()
    admitted = submitter.submit(payload(c))
    assert admitted.can_schedule
    submitter.finish(admitted)


def test_completion_requests_are_independent_and_may_arrive_out_of_order():
    c = coordinator(groups=2)
    submitter = TopKSubmitter(c)
    deferred = submitter.submit(payload(c, ('a', 'b'), torch.tensor([[0], [0]]), torch.tensor([0, 1])))
    a, b = deferred.metadata.command.page_transfers
    with pytest.raises(ValueError, match='topology'):
        submitter.completer.complete(a.transfer_id, 'b', 0)
    assert not submitter.completer.complete(b.transfer_id, 'b', 1)
    assert submitter.completer.complete(b.transfer_id, 'b', 0)
    assert c.planners['a'].tracker.pages[0].state is PageState.RESTORING
    ready_b = submitter.submit(payload(c, ('b',)))
    assert ready_b.can_schedule
    submitter.finish(ready_b)
    assert not submitter.completer.complete(a.transfer_id, 'a', 0)
    assert submitter.completer.complete(a.transfer_id, 'a', 1)


def test_blocked_pages_cannot_be_bypassed_by_selecting_other_resident_rows():
    c = coordinator(capacity=1, resident=(1,))
    c.planners['a'].leases.acquire(1, step=0)
    c.plan_step({'a': [0]})  # capacity blocked by a compute lease; no transfer yet
    submitter = TopKSubmitter(c)
    result = submitter.submit(payload(c, positions=torch.tensor([[2]])))
    assert isinstance(result, Deferred) and result.reason == 'blocked_pages'
    c.release_lease('a', 1)
    # Retrying the original requirement can progress through spill, then restore.
    for _ in range(2):
        result = submitter.submit(payload(c))
        assert isinstance(result, Deferred)
        transfer, = result.metadata.command.page_transfers
        assert submitter.completer.complete(transfer.transfer_id, 'a', 0)
    admitted = submitter.submit(payload(c))
    assert admitted.can_schedule
    submitter.finish(admitted)


def test_stale_physical_table_is_deferred_even_when_resident():
    c = coordinator(resident=(0,))
    bad = TopKSubmission.build(['a'], torch.tensor([[0]]), torch.tensor([0]), torch.zeros((1, 4), dtype=torch.int32), block_size=2)
    result = TopKSubmitter(c).submit(bad)
    assert isinstance(result, Deferred) and result.reason == 'stale_block_table'
    assert not c.planners['a'].leases.pinned_ids()


def test_geometry_and_completion_topology_mismatches_rejected():
    c = coordinator(groups=2)
    single = payload(coordinator())
    with pytest.raises(ValueError, match='geometry'):
        TopKSubmitter(c).submit(single)
    with pytest.raises(ValueError, match='topology'):
        CPUFakeCompleter(c, CompletionTopology(1))
    topology = CompletionTopology(2)
    topology.expect(1, 'a')
    with pytest.raises(ValueError, match='already'):
        topology.expect(1, 'a')
    with pytest.raises(ValueError, match='topology'):
        topology.complete(1, 'a', 2)
    assert topology.pending_for('a') == (1,)


def test_empty_submission_and_finish_handle_ownership():
    c = coordinator()
    empty = TopKSubmission.build([], torch.empty((0, 2), dtype=torch.int32),
                                 torch.empty(0, dtype=torch.int64), torch.empty((0, 0), dtype=torch.int32), block_size=2)
    submitter, other = TopKSubmitter(c), TopKSubmitter(c)
    admitted = submitter.submit(empty)
    assert admitted.can_schedule and admitted.submission.valid_counts[0].numel() == 0
    with pytest.raises(ValueError, match='belong'):
        other.finish(admitted)
    submitter.finish(admitted)


def test_disabled_adapter_cannot_appear_to_admit_a_paging_step(monkeypatch):
    c = coordinator()
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    result = TopKSubmitter(c).submit(None)
    assert isinstance(result, Deferred) and result.reason == 'residency_disabled'
    assert c.step == 0 and not c.outstanding_transfers


def test_cancel_free_readmit_does_not_inherit_stale_completion_or_page_requirements():
    c = coordinator()
    submitter = TopKSubmitter(c)
    deferred = submitter.submit(payload(c, positions=torch.tensor([[6]])))
    old_transfer, = deferred.metadata.command.page_transfers
    c.complete_transfer(old_transfer.transfer_id, failed=True)
    c.free('a')
    c.register_request('a', 1, resident_pages=(0,))
    admitted = submitter.submit(payload(c))
    assert admitted.can_schedule and submitter.topology.pending_for('a') == ()
    submitter.finish(admitted)
