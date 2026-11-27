# SPDX-License-Identifier: Apache-2.0
"""CPU prefill plan and source staging, including source lease lifetime."""
import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.prefill_stage import prepare_prefill_stage, finish_prefill_stage


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def setup(groups=1):
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=5,
                            num_resident_groups=groups)
    c.register_request('r', 3, resident_pages=(1,))
    host = tuple(torch.arange(30, dtype=torch.uint8).view(10, 3) + g * 40 for g in range(groups))
    resident = tuple(torch.zeros(4, 3, dtype=torch.uint8) for _ in range(groups))
    for h, r in zip(host, resident):
        r[2:4] = h[2:4] + 10
    return c, host, resident


@pytest.mark.parametrize('groups', [1, 2, 3])
def test_staged_rows_shapes_masks_and_equality(groups):
    c, hosts, residents = setup(groups)
    h, r = (hosts[0], residents[0]) if groups == 1 else (hosts, residents)
    stage = prepare_prefill_stage(c, ['r'], torch.tensor([5]), host_cache=h, resident_cache=r)
    assert stage.can_schedule
    assert stage.plan.block_table.shape == (1, 3)
    assert stage.plan.row_ids.shape == (1, 8)  # null plus three source pages
    assert stage.plan.row_ids.tolist() == [list(range(8))]
    assert stage.plan.miss_mask.tolist() == [[0, 0, 1, 1, 0, 0, 1, 1]]
    for g, cache in enumerate(stage.group_caches):
        expected = hosts[g][:6].clone()
        expected[2:4] = residents[g][2:4]
        assert torch.equal(cache[2:], expected)
        assert not cache[:2].any()
        assert stage.group_resident_row_ids[g][0, 4:6].tolist() == [2, 3]
    stats = finish_prefill_stage(stage)
    assert stats['released_pages'] == 3
    assert not c.planners['r'].leases.pinned_ids()
    assert finish_prefill_stage(stage) == stats


def test_repeated_request_chunks_coalesce_and_padding_is_not_a_miss():
    c, hosts, residents = setup()
    stage = prepare_prefill_stage(c, ['r', 'r'], torch.tensor([2, 4]),
                                  host_cache=hosts[0], resident_cache=residents[0])
    table = stage.plan.block_table
    assert table[0, 0] == table[1, 0]
    assert table[0, 1] == 0
    assert stage.pinned_pages == {'r': (0, 1)}
    assert int((stage.plan.row_ids >= 0).sum()) == 6  # null plus two unique pages
    assert int(stage.plan.miss_mask.sum()) == 2  # only host page 0
    assert not stage.group_caches[0][stage.plan.row_ids.flatten() < 0].any()
    finish_prefill_stage(stage)


def test_stage_leases_prevent_eviction_and_free_until_finished():
    c, hosts, residents = setup()
    stage = prepare_prefill_stage(c, ['r'], torch.tensor([6]),
                                  host_cache=hosts[0], resident_cache=residents[0])
    assert c.plan_step({'r': [0]}).command is None  # page 1 cannot be evicted
    assert all(c.manager.host.is_pinned(('r', p)) for p in range(3))
    c.free('r')
    assert 'r' in c.finishing_requests
    finish_prefill_stage(stage)
    assert not c.planners and c.manager.host.free_count == 5


def test_pending_page_defers_without_leaking_stage_leases():
    c, _, _ = setup()
    meta = c.plan_step({'r': [0]})  # page 1 spills
    assert meta.command
    stage = prepare_prefill_stage(c, ['r'], torch.tensor([4]))
    assert not stage.can_schedule and stage.plan is None and not stage.pinned_pages
    assert stage.metadata.blocked_pages == {'r': (1,)}
    finish_prefill_stage(stage)


@pytest.mark.parametrize('requests,lens', [([], []), (['r'], [0])])
def test_empty_stage(requests, lens):
    c, h, r = setup()
    stage = prepare_prefill_stage(c, requests, torch.tensor(lens, dtype=torch.int64),
                                  host_cache=h[0], resident_cache=r[0])
    assert stage.can_schedule and stage.plan.row_ids.numel() == 0
    assert stage.group_caches[0].shape == (0, 3)
    finish_prefill_stage(stage)


def test_invalid_sequence_rejected_before_pin():
    c, _, _ = setup()
    with pytest.raises(ValueError):
        prepare_prefill_stage(c, ['r'], torch.tensor([100]))
    assert not c.planners['r'].leases.pinned_ids()


def test_flag_off_does_not_touch_inputs(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    stage = prepare_prefill_stage(None, object(), object())
    assert not stage.enabled and stage.can_schedule
    assert finish_prefill_stage(stage) == {}


def test_prefill_access_order_updates_global_lru():
    c = HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=4)
    c.register_request('a', 2, resident_pages=(0,))
    c.register_request('b', 2, resident_pages=(0,))
    for rid in ('b', 'a'):
        stage = prepare_prefill_stage(c, [rid], torch.tensor([2]))
        finish_prefill_stage(stage)
    transfer, = c.plan_step({'a': [2]}).command.page_transfers
    assert c.outstanding_transfers[transfer.transfer_id].request_id == 'b'
