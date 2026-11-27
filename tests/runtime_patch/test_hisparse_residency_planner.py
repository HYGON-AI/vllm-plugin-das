# SPDX-License-Identifier: Apache-2.0
"""CPU planning tests: selection, LRU, leases and completion boundaries."""
import pytest
import torch

from vllm_hcu.hisparse.lease import LeaseError
from vllm_hcu.hisparse.manager_glue import HiSparseManagerGlue, SlotCapacityError
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.residency_planner import ResidencyPlanner


def planner(capacity=2, pages=5, resident=(), tail=0):
    glue = HiSparseManagerGlue(capacity, pages)
    p = ResidencyPlanner('r', block_size=4, manager=glue, active_tail_pages=tail)
    p.register_pages(pages, resident_pages=resident)
    return p


def plan(p, indices, **kwargs):
    return p.plan(indices, p.manager.host, p.manager.resident.capacity, **kwargs)


def test_topk_union_and_padding():
    p = planner()
    indices = torch.tensor([[0, 3, -1], [4, 7, -8]], dtype=torch.int64)
    assert p.needed_pages(indices) == [0, 1]
    result = plan(p, indices)
    assert result.needed_pages == result.blocked_pages == [0, 1]
    assert [t.host_block_id for t in result.transfers] == [0, 1]
    assert all(t.restore for t in result.transfers)
    assert result.update.block_ids == ([0] * 5,)
    for t in result.transfers:
        p.complete_transfer(t.transfer_id)
    assert plan(p, indices).blocked_pages == []
    assert plan(p, indices).transfers == []
    assert p.residency_update().block_ids == ([1, 2, 0, 0, 0],)


@pytest.mark.parametrize('bad', [[20], [1.2], [True], [[0], [999]]])
def test_invalid_indices_do_not_mutate(bad):
    p = planner()
    with pytest.raises(ValueError):
        plan(p, bad)
    assert p.step == 0 and p.manager.resident.free_count == 2
    assert not p.pending


def test_non_cpu_input_rejected_without_conversion():
    class Indices:
        device = type('Device', (), {'type': 'meta'})()

        def tolist(self):
            raise AssertionError('must not copy non-CPU indices')

    with pytest.raises(ValueError, match='CPU'):
        plan(planner(), Indices())


def test_capacity_rejection_is_atomic():
    p = planner(capacity=1)
    with pytest.raises(SlotCapacityError):
        plan(p, [0, 4])
    assert not p.pending and p.step == 0


def test_spill_then_restore_reuses_slot_only_after_completion():
    p = planner(resident=(0, 1))
    result = plan(p, [8])
    assert result.spill_candidates == [0]
    spill, = result.transfers
    assert not spill.restore
    assert p.tracker.pages[0].state is PageState.SPILLING
    assert p.manager.resident.free_count == 0
    assert plan(p, [8]).transfers == []  # no excess eviction while spilling
    with pytest.raises(LeaseError):
        p.manager.resident.free(('r', 0))
    p.complete_transfer(spill.transfer_id)
    assert p.tracker.pages[0].state is PageState.HOST
    result = plan(p, [8])
    restore, = result.transfers
    assert restore.restore and restore.resident_block_ids == spill.resident_block_ids
    assert p.leases.is_pinned(2)
    assert plan(p, [8]).transfers == []
    p.complete_transfer(restore.transfer_id)
    assert plan(p, [8]).blocked_pages == []


def test_strict_lru_before_dirty_priority_and_deterministic_ties():
    p = planner(capacity=3, resident=(0, 1, 2))
    p.tracker.pages[0].dirty = False
    p.tracker.touch(0, step=1)
    p.tracker.touch(1, step=2)
    p.tracker.touch(2, step=3)
    assert plan(p, [12]).spill_candidates == [0]
    q = planner(capacity=3, resident=(2, 1, 0))
    assert plan(q, [12]).spill_candidates == [0]


def test_leases_block_spill_then_release_allows_progress():
    p = planner(capacity=1, resident=(0,))
    p.leases.acquire(0, step=1)
    assert plan(p, [4]).transfers == []
    assert plan(p, [4]).blocked_pages == [1]
    p.leases.release(0)
    assert plan(p, [4]).spill_candidates == [0]


def test_needed_resident_page_cannot_be_victim():
    p = planner(resident=(0, 1))
    assert plan(p, [0, 8]).spill_candidates == [1]


def test_active_tail_policy_protects_pages():
    p = planner(capacity=1, resident=(0,), tail=1)
    assert plan(p, [4]).transfers == []


@pytest.mark.parametrize('restore', [False, True])
def test_failed_transfers_roll_back_and_release_pins(restore):
    p = planner(capacity=1, resident=() if restore else (0,))
    result = plan(p, [0] if restore else [4])
    t, = result.transfers
    p.complete_transfer(t.transfer_id, failed=True)
    assert p.tracker.pages[0].state is (PageState.HOST if restore else PageState.RESIDENT)
    assert not p.leases.pinned_ids()
    assert not p.manager.host.is_pinned(('r', 0))
    assert p.manager.resident.free_count == (1 if restore else 0)
    assert len(plan(p, [0] if restore else [4]).transfers) == 1


def test_host_pool_and_capacity_validation():
    p = planner()
    with pytest.raises(ValueError):
        p.plan([], HiSparseManagerGlue(2, 5).host, 2)
    with pytest.raises(ValueError):
        p.plan([], p.manager.host, 3)


def test_registration_capacity_failure_leaves_no_allocations():
    p = planner(capacity=1, pages=0)
    with pytest.raises(SlotCapacityError):
        p.register_pages(2)
    assert not p.tracker.pages and not p.manager.host.page_to_slot


def test_free_refuses_inflight_then_releases_both_pools():
    p = planner()
    t, = plan(p, [0]).transfers
    with pytest.raises(RuntimeError):
        p.free()
    p.complete_transfer(t.transfer_id)
    p.free()
    assert p.manager.resident.free_count == 2
    assert p.manager.host.free_count == 5
