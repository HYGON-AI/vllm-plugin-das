# SPDX-License-Identifier: Apache-2.0
"""Atomic logical-page residency across independent CPU group slots."""
import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.decode_step import prepare_decode_step, finish_decode_step
from vllm_hcu.hisparse.manager_glue import HiSparseManagerGlue, SlotCapacityError
from vllm_hcu.hisparse.residency import PageState


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def config(groups=2, capacity=2):
    c = HiSparseCoordinator(block_size=2, resident_capacity=capacity, host_capacity=4,
                            num_resident_groups=groups)
    host = tuple(torch.arange(24, dtype=torch.int32).view(8, 3) + g * 100 for g in range(groups))
    resident = tuple(torch.zeros((pool.capacity + 1) * 2, 3, dtype=torch.int32)
                     for pool in c.manager.resident_groups)
    return c, host, resident


@pytest.mark.parametrize('groups', [2, 3])
def test_all_group_copies_and_residency_updates(groups):
    c, hosts, residents = config(groups)
    c.register_request('r', 4)
    kvs = tuple({'r': torch.zeros_like(h)} for h in hosts)
    indices = {'r': torch.tensor([[5, 2, -1]])}
    step = prepare_decode_step(c, indices, kv_caches=kvs, host_cache=hosts, resident_cache=residents)
    assert len(step.metadata.residency_updates['r'].block_ids) == groups
    for t in step.transfers:
        assert len(t.resident_block_ids) == groups
        for pool in c.manager.resident_groups:
            assert pool.is_pinned(('r', t.host_block_id))
    for g in range(groups):
        scratch = step.group_compact_caches[g]['r']
        assert torch.equal(scratch[step.remapped_topk_indices['r'][0, :2]], hosts[g][[5, 2]])
    stats = finish_decode_step(step, host_cache=hosts, resident_cache=residents)
    assert stats['restores'] == 2 and stats['copied_rows'] == groups * 4
    assert not c.outstanding_transfers
    assert not c.planners['r'].leases.pinned_ids()
    update = c.planners['r'].residency_update()
    for g in range(groups):
        assert update.block_ids[g] == [0, 1, 2, 0]
        assert torch.equal(residents[g][2:6], hosts[g][2:6])


@pytest.mark.parametrize('capacities', [(3, 1), (2, 3, 1)])
def test_most_constrained_group_drives_capacity_and_eviction(capacities):
    c, hosts, residents = config(len(capacities), capacities)
    c.register_request('r', 4, resident_pages=(0,))
    for g in range(len(capacities)):
        residents[g][2:4] = hosts[g][:2] + 5
    with pytest.raises(SlotCapacityError):
        c.plan_step({'r': [0, 2]})
    step = prepare_decode_step(c, {'r': [2]})
    t, = step.transfers
    assert not t.restore
    assert all(pool.is_pinned(('r', 0)) for pool in c.manager.resident_groups)
    finish_decode_step(step, host_cache=hosts, resident_cache=residents)
    assert all(torch.equal(h[:2], r[2:4]) for h, r in zip(hosts, residents))
    step = prepare_decode_step(c, {'r': [2]})
    assert step.transfers[0].restore
    finish_decode_step(step, host_cache=hosts, resident_cache=residents)
    assert all(('r', 0) not in pool.page_to_slot for pool in c.manager.resident_groups)


@pytest.mark.parametrize('groups', [2, 3])
def test_lease_protects_every_group_until_released(groups):
    c, _, _ = config(groups, 1)
    c.register_request('r', 4, resident_pages=(0,))
    c.planners['r'].leases.acquire(0, step=1)
    assert c.plan_step({'r': [2]}).command is None
    assert all(pool.page_to_slot == {('r', 0): 1} for pool in c.manager.resident_groups)
    c.release_lease('r', 0)
    meta = c.plan_step({'r': [2]})
    t, = meta.command.page_transfers
    c.complete_transfer(t.transfer_id, failed=True)
    assert all(not pool.is_pinned(('r', 0)) for pool in c.manager.resident_groups)
    assert c.planners['r'].tracker.pages[0].state is PageState.RESIDENT


def test_determinism_across_registration_order():
    def victim(order):
        c, _, _ = config(3, 2)
        for rid in order:
            c.register_request(rid, 2, resident_pages=(0,))
        meta = c.plan_step({'b': [0, 2]})
        t, = meta.command.page_transfers
        return c.outstanding_transfers[t.transfer_id].request_id
    assert victim(['b', 'a']) == victim(['a', 'b']) == 'a'


def test_group_allocation_failure_is_atomic():
    glue = HiSparseManagerGlue((2, 0), 2, 2)
    with pytest.raises(SlotCapacityError):
        glue.allocate_resident(('r', 0))
    assert all(not pool.page_to_slot for pool in glue.resident_groups)


def test_bad_later_group_is_rejected_before_any_copy():
    c, hosts, residents = config(2)
    c.register_request('r', 4)
    step = prepare_decode_step(c, {'r': [0]})
    with pytest.raises(ValueError, match='cover'):
        finish_decode_step(step, host_cache=hosts, resident_cache=(residents[0], residents[1][:1]))
    assert not residents[0].any()
    assert not c.outstanding_transfers
    assert all(pool.free_count == 2 for pool in c.manager.resident_groups)
