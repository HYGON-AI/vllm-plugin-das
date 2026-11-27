# SPDX-License-Identifier: Apache-2.0
"""Pure CPU admission/step/finish/free/preemption state transitions."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler
from vllm_hcu.hisparse.engine_glue import EngineResidencyGlue, EngineSubmission, RequestAdmission
from vllm_hcu.hisparse.residency import PageState


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def setup(groups=1):
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=3,
                            num_resident_groups=groups)
    hosts = tuple(torch.arange(18, dtype=torch.int32).view(6, 3) + g * 100 for g in range(groups))
    residents = tuple(torch.zeros(4, 3, dtype=torch.int32) for _ in range(groups))
    engine = EngineResidencyGlue(c, host_cache=hosts[0] if groups == 1 else hosts,
                                resident_cache=residents[0] if groups == 1 else residents)
    return c, engine, hosts, residents


@pytest.mark.parametrize('groups', [1, 2, 3])
def test_admission_deferral_retry_finish_and_free(groups):
    c, engine, hosts, residents = setup(groups)
    step = engine.submit(EngineSubmission(admissions={'r': RequestAdmission(3)},
                                          topk_indices={'r': [0]}))
    assert not step.can_schedule and c.blocked
    stats = engine.finish()
    assert stats['restores'] == 1
    assert all(torch.equal(r[2:4], h[:2]) for h, r in zip(hosts, residents))
    retry = engine.submit(EngineSubmission(topk_indices={'r': [0]}, written_tail_pages={'r': [0]}))
    assert retry.can_schedule and retry.handle.pinned_pages == {'r': (0,)}
    engine.finish()
    engine.submit(EngineSubmission(finished_requests=('r',)))
    engine.finish()
    assert not c.planners and not c.outstanding_transfers
    assert not engine.statuses and c.manager.host.free_count == 3


@pytest.mark.parametrize('groups', [1, 3])
def test_preempt_releases_live_step_leases_and_spills_dirty_bytes(groups):
    c, engine, hosts, residents = setup(groups)
    engine.submit(EngineSubmission(admissions={'r': RequestAdmission(3, (0,))},
                                   topk_indices={'r': [0]}, written_tail_pages={'r': [0]}))
    for g, resident in enumerate(residents):
        resident[2:4] = g + 80
    preempt = engine.submit(EngineSubmission(preempted_requests=('r',)))
    assert not preempt.can_schedule and not preempt.metadata.can_schedule
    assert engine.statuses['r'] == 'preempting'
    assert len(preempt.metadata.command.page_transfers) == 1
    stats = engine.finish()
    assert stats['preempt_copied_rows'] == 2 * groups
    assert engine.statuses['r'] == 'preempted'
    assert all(bool((h[:2] == g + 80).all()) for g, h in enumerate(hosts))
    assert all(not pool.page_to_slot for pool in c.manager.resident_groups)
    assert len(c.manager.host.page_to_slot) == 3
    resume = engine.submit(EngineSubmission(topk_indices={'r': [0]}))
    assert not resume.can_schedule
    engine.finish()
    assert engine.statuses['r'] == 'active'
    assert all(bool((r[2:4] == g + 80).all()) for g, r in enumerate(residents))


def test_planner_only_preemption_waits_for_external_ack():
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=2)
    engine = EngineResidencyGlue(c)
    engine.submit(EngineSubmission(admissions={'r': RequestAdmission(2, (0,))}))
    engine.finish()
    step = engine.submit(EngineSubmission(preempted_requests=('r',)))
    engine.finish()
    assert c.outstanding_transfers and engine.statuses['r'] == 'preempting'
    transfer, = step.metadata.command.page_transfers
    c.complete_transfer(transfer.transfer_id)
    engine.submit(EngineSubmission())
    engine.finish()
    assert engine.statuses['r'] == 'preempted'


def test_external_lease_defers_preemption_then_retry_spills():
    c, engine, _, _ = setup()
    c.register_request('r', 3, resident_pages=(0,))
    c.planners['r'].leases.acquire(0, step=1)
    step = engine.submit(EngineSubmission(preempted_requests=('r',)))
    assert not step.can_schedule and step.metadata.command is None
    engine.finish()
    assert engine.statuses['r'] == 'preempting'
    c.release_lease('r', 0)
    engine.submit(EngineSubmission())
    engine.finish()
    assert engine.statuses['r'] == 'preempted'


def test_free_cancels_pending_restore_and_releases_all_slots():
    c, engine, _, _ = setup()
    engine.submit(EngineSubmission(admissions={'r': RequestAdmission(3)}, topk_indices={'r': [0]}))
    engine.submit(EngineSubmission(finished_requests=('r',)))
    engine.finish()
    assert c.manager.resident.free_count == 1 and c.manager.host.free_count == 3
    assert not c.outstanding_transfers


def test_prefill_lifecycle_then_preemption_and_free():
    c, engine, _, _ = setup()
    stage = engine.submit(EngineSubmission(admissions={'r': RequestAdmission(3)},
                                           prefill_seq_lens={'r': 5}))
    assert stage.can_schedule and stage.kind == 'prefill'
    assert stage.handle.plan.block_table.shape == (1, 3)
    engine.finish()
    engine.submit(EngineSubmission(preempted_requests=('r',)))
    engine.finish()
    assert engine.statuses['r'] == 'preempted'
    engine.submit(EngineSubmission(finished_requests=('r',)))
    engine.finish()
    assert not engine.statuses and not c.planners


def test_scheduler_lifecycle_hook_remains_planner_only():
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=2)
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(c)
    meta = scheduler.build_connector_meta(SimpleNamespace(hisparse_lifecycle=EngineSubmission(
        admissions={'r': RequestAdmission(2)}, topk_indices={'r': [0]})))
    assert not meta.can_schedule and meta.command
    scheduler.finish_decode_step()
    assert c.outstanding_transfers
    scheduler.finish_request('r')
    assert not c.planners and not c.outstanding_transfers


def test_flag_off_is_exact_noop(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    engine = EngineResidencyGlue(None, host_cache=object())
    original = object()
    result = engine.submit(original)
    assert result.submission is original and result.can_schedule and not result.enabled
    assert engine.finish() == {} and not engine.statuses


def test_invalid_stop_and_schedule_is_atomic():
    c, engine, _, _ = setup()
    with pytest.raises(ValueError):
        engine.submit(EngineSubmission(admissions={'r': RequestAdmission(3)},
                                       topk_indices={'r': [0]}, finished_requests=('r',)))
    assert not c.planners


def test_active_step_requires_finish():
    _, engine, _, _ = setup()
    engine.submit(EngineSubmission())
    with pytest.raises(RuntimeError, match='finish'):
        engine.submit(EngineSubmission())
    engine.finish()
    assert engine.finish() == {}


def test_batched_submission_converts_global_ids_and_preserves_query_order():
    c = HiSparseCoordinator(block_size=2, resident_capacity=3, host_capacity=4)
    engine = EngineResidencyGlue(c)
    submission = EngineSubmission(
        admissions={'a': RequestAdmission(2, (0,)), 'b': RequestAdmission(2, (0,))},
        batch_topk_indices=torch.tensor([[0, 1], [0, 1], [2, -1], [0, 0]]),
        req_id_per_token=torch.tensor([1, 0, 1, -1]), block_table=torch.tensor([[1, 0], [2, 0]]),
        request_ids=('a', 'b'), block_stride_rows=4,
    )
    result = engine.submit(submission)
    assert not result.can_schedule
    assert result.metadata.blocked_pages == {'b': (1,)}
    assert result.global_ids.tolist() == [[8, 9], [4, 5], [-1, -1], [-1, -1]]
    assert result.valid_counts.tolist() == [2, 2, 0, 0]
    assert result.handle.pinned_pages == {'a': (0,), 'b': (0,)}
    assert submission.topk_indices == {}  # original input is not rewritten
    engine.finish()


def test_legacy_decode_submission_can_be_freed_via_lifecycle_without_leaks():
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=2)
    c.register_request('r', 2, resident_pages=(0,))
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(c)
    scheduler.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [0]},
                                                   hisparse_written_tail_pages={'r': [0]}))
    assert c.planners['r'].leases.is_pinned(0)
    scheduler.build_connector_meta(SimpleNamespace(hisparse_lifecycle=EngineSubmission(finished_requests=('r',))))
    scheduler.finish_decode_step()
    assert not c.planners and c.manager.host.free_count == 2
