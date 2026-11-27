"""Wheel-shaped scheduler/connector callbacks, without importing GPU runners."""
import ast
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from _hisparse_integration_fakes import (
    SchedulerOutput, NewRequestData, CachedRequestData, KVCacheBlocks, KVCacheBlock,
    Request, KVConnectorOutput,
)
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler, HiSparseConnector
from vllm_hcu.hisparse.engine_glue import EngineSubmission
from vllm_hcu.hisparse.integration.engine_patch import EngineIntegration
from vllm_hcu.hisparse.integration.data_movement import CPUTransferApplier
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.submission import Deferred


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def binding(capacity=2, resident=(0,)):
    c = HiSparseCoordinator(block_size=2, resident_capacity=capacity, host_capacity=4)
    c.register_request('r', 2, resident_pages=resident)
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(c)
    return c, scheduler, scheduler._hooks()


def output(*, new=False, preempted=None, finished=None, scheduled=True):
    return SchedulerOutput(scheduled_new_reqs=[NewRequestData('r', ([1, 2],), 4)] if new else [],
        num_scheduled_tokens={'r':1} if scheduled else {}, total_num_scheduled_tokens=int(scheduled),
        finished_req_ids=finished or set(), preempted_req_ids=preempted)


def test_connector_prepare_finish_with_wheel_shaped_output_and_explicit_topk():
    c, scheduler, hooks = binding()
    conn = HiSparseConnector.__new__(HiSparseConnector)
    conn.connector_scheduler = scheduler
    conn.submit_topk(EngineSubmission(topk_indices={'r':[0, 1]}, written_tail_pages={'r':(0,)}))
    step_output = output(new=True)
    before = repr(step_output)
    meta = conn.build_connector_meta(step_output)
    assert meta.can_schedule and repr(step_output) == before
    assert hooks.last_result.can_schedule
    assert c.planners['r'].leases.is_pinned(0)
    conn.update_connector_output(KVConnectorOutput())
    assert not c.planners['r'].leases.pinned_ids()
    assert hooks.finish_step() == {}


def test_allocation_callback_uses_computed_prefix_not_uninitialized_lookahead():
    c = HiSparseCoordinator(block_size=2, resident_capacity=10, host_capacity=8)
    hooks = EngineIntegration(c)
    request = Request('r', 2)
    blocks = KVCacheBlocks(([KVCacheBlock(9), KVCacheBlock(7), KVCacheBlock(4)],))
    hooks.on_new_request(request)
    assert not c.planners
    hooks.update_state_after_alloc(request, blocks, 0)
    assert len(c.planners['r'].tracker.pages) == 1
    assert hooks.block_ids['r'] == ((9, 7, 4),)
    hooks.update_state_after_alloc(request, blocks, 2)
    assert len(c.planners['r'].tracker.pages) == 2


def test_blocked_defer_copy_retry_and_finish_release():
    c, scheduler, hooks = binding(capacity=1)
    hosts, residents = torch.arange(16).view(8, 2), torch.zeros(4, 2, dtype=torch.int64)
    mover = CPUTransferApplier(hosts, residents, block_size=2,
        acknowledge=lambda tid, rid, group, rank: c.complete_transfer(tid))
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[2]}))
    first = hooks.begin_step(output())
    assert not first.can_schedule
    spill, = first.metadata.command.page_transfers
    assert not spill.restore
    hooks.finish_step()
    required = c.blocked_pages.copy()
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))  # attempt to bypass pending requirement
    deferred = hooks.begin_step(output())
    assert isinstance(deferred, Deferred) and deferred.reason == 'transfers_pending'
    assert c.blocked_pages == required and set(c.outstanding_transfers) == {spill.transfer_id}
    mover.apply([spill], {spill.transfer_id:'r'})
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    assert hooks.begin_step(output()).reason == 'blocked_pages'
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[2]}))
    restore_step = hooks.begin_step(output())
    restore, = restore_step.metadata.command.page_transfers
    assert restore.restore and not restore_step.can_schedule
    hooks.finish_step()
    mover.apply([restore], {restore.transfer_id:'r'})
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[2]}))
    ready = hooks.begin_step(output())
    assert ready.can_schedule and c.planners['r'].leases.is_pinned(1)
    assert torch.equal(residents[2:4], hosts[2:4])
    hooks.finish_step()
    assert not c.planners['r'].leases.pinned_ids()


@pytest.mark.parametrize('callback', ['request_finished', 'request_finished_all_groups'])
def test_finished_callback_cancels_and_frees_host_slots(callback):
    c, _, hooks = binding()
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    hooks.begin_step(output(new=True))
    assert getattr(hooks, callback)(Request('r', 4), [1, 2]) == (False, None)
    assert not c.planners and c.manager.host.free_count == 4
    assert not hooks.block_ids and not c.outstanding_transfers


def test_preempt_active_compute_then_resume_replaces_cached_block_deltas():
    c, _, hooks = binding(capacity=1)
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    hooks.begin_step(output(new=True))
    result = hooks.begin_step(output(preempted={'r'}, scheduled=False))
    assert not result.can_schedule and not c.planners['r'].leases.pin_count(0) > 1
    spill, = result.metadata.command.page_transfers
    hooks.finish_step()
    c.complete_transfer(spill.transfer_id)
    resumed = SchedulerOutput(scheduled_cached_reqs=CachedRequestData(
        ['r'], {'r'}, [([7, 4],)], [4]), num_scheduled_tokens={'r':1})
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    restore_step = hooks.begin_step(resumed)
    assert hooks.block_ids['r'] == ((7, 4),)
    restore, = restore_step.metadata.command.page_transfers
    hooks.finish_step(); c.complete_transfer(restore.transfer_id)
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    assert hooks.begin_step(output()).can_schedule
    hooks.finish_step()
    assert not c.planners['r'].leases.pinned_ids()


def test_cached_blocks_append_except_on_resume_and_snapshot_inputs():
    _, _, hooks = binding()
    hooks.begin_step(output(new=True, scheduled=False)); hooks.finish_step()
    delta = [9]
    cached = CachedRequestData(['r'], set(), [(delta,)], [4])
    hooks.begin_step(SchedulerOutput(scheduled_cached_reqs=cached)); hooks.finish_step()
    delta.append(88)
    assert hooks.block_ids['r'] == ((1, 2, 9),)


def test_missing_indexer_input_is_explicit_deferred_and_does_not_run():
    _, scheduler, hooks = binding()
    metadata = scheduler.build_connector_meta(output(new=True))
    assert not metadata.can_schedule
    assert isinstance(hooks.last_result, Deferred)
    assert hooks.last_result.reason == 'topk_unavailable'
    assert hooks.lifecycle.active is None


def test_running_step_cannot_be_admitted_twice():
    c, _, hooks = binding()
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    hooks.begin_step(output())
    before = c.planners['r'].leases.pin_count(0)
    assert hooks.begin_step(output()).reason == 'step_running'
    assert c.planners['r'].leases.pin_count(0) == before
    hooks.finish_step()


def test_missing_topk_does_not_lose_preemption_transfer_commands():
    c, _, hooks = binding()
    c.register_request('other', 1)
    out = SchedulerOutput(preempted_req_ids={'r'}, num_scheduled_tokens={'other':1})
    result = hooks.begin_step(out)
    assert result.reason == 'topk_unavailable' and result.metadata.command.page_transfers
    for transfer in result.metadata.command.page_transfers:
        c.complete_transfer(transfer.transfer_id)
    assert not c.outstanding_transfers


@pytest.mark.parametrize('bad', ['groups', 'cached_lengths', 'topk_mismatch'])
def test_bad_wheel_payload_fails_before_compute_leases(bad):
    c, _, hooks = binding()
    out = output(new=True)
    if bad == 'groups': out.scheduled_new_reqs[0].block_ids = ([1], [2])
    if bad == 'cached_lengths': out.scheduled_cached_reqs = CachedRequestData(['r'])
    if bad == 'topk_mismatch': hooks.set_step_input(EngineSubmission(topk_indices={'other':[0]}))
    with pytest.raises(ValueError): hooks.begin_step(out)
    assert not c.planners['r'].leases.pinned_ids()


def test_flag_off_integration_and_connector_are_noops(monkeypatch):
    c, scheduler, hooks = binding()
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    poison = object()
    hooks.on_new_request(poison); hooks.update_state_after_alloc(poison, poison, poison)
    hooks.set_step_input(poison)
    step = hooks.begin_step(poison)
    assert not step.enabled and step.submission is poison
    assert hooks.request_finished(poison, poison) == (False, None)
    assert hooks.finish_step() == {}
    conn = HiSparseConnector.__new__(HiSparseConnector)
    conn.connector_scheduler = scheduler
    conn.submit_topk(poison)
    assert not conn.build_connector_meta(poison).has_work()
    assert conn.request_finished(poison, poison) == (False, None)
    assert hooks.block_ids == {} and c.manager.host.free_count == 2


def test_fake_attributes_and_callback_signatures_match_installed_wheel_ast():
    import inspect
    root = Path('/usr/local/lib/python3.10/dist-packages/vllm')
    for path, cls in [('v1/core/sched/output.py', SchedulerOutput),
                      ('v1/core/sched/output.py', NewRequestData),
                      ('v1/core/sched/output.py', CachedRequestData),
                      ('v1/outputs.py', KVConnectorOutput)]:
        tree = ast.parse((root/path).read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
        names = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
        assert {f.name for f in fields(cls)} <= names
    tree = ast.parse((root/'distributed/kv_transfer/kv_connector/v1/base.py').read_text())
    for method in ['on_new_request', 'update_state_after_alloc', 'request_finished', 'request_finished_all_groups']:
        candidates = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == method]
        assert candidates
        assert [a.arg for a in candidates[0].args.args] == list(inspect.signature(getattr(EngineIntegration, method)).parameters)


def test_explicit_batched_submission_rejects_cuda_double_before_state_changes():
    _, _, hooks = binding()
    fake = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    with pytest.raises(NotImplementedError, match='CUDA'):
        hooks.set_step_input(EngineSubmission(batch_topk_indices=fake))
    assert hooks.lifecycle.active is None


def test_integration_imports_do_not_install_hooks_or_load_runner():
    import os
    import subprocess
    import sys
    env = dict(os.environ)
    env.pop('VLLM_HCU_HISPARSE_RESIDENCY', None)
    script = '''
import importlib, os, sys
before = dict(os.environ)
for module in ('engine_patch', 'attention_patch', 'manager_patch', 'data_movement'):
    importlib.import_module('vllm_hcu.hisparse.integration.' + module)
assert dict(os.environ) == before
assert 'vllm.v1.worker.gpu.model_runner' not in sys.modules
assert 'vllm_hcu.v1.attention.ops.flashmla' not in sys.modules
from vllm_hcu.hisparse.sparse_gather import _HOST_SOURCES
assert not _HOST_SOURCES
'''
    subprocess.run([sys.executable, '-c', script], env=env, check=True, timeout=40)


def test_written_tail_requirement_makes_progress_across_reclamation_retries():
    c, _, hooks = binding(resident=())
    c.register_request('idle', 1, resident_pages=(0,))
    def attempt():
        hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}, written_tail_pages={'r':(1,)}))
        result = hooks.begin_step(output())
        hooks.finish_step()
        if result.metadata.command:
            for transfer in result.metadata.command.page_transfers:
                c.complete_transfer(transfer.transfer_id)
        return result
    assert not attempt().can_schedule  # spill idle, restore first selected page
    second = attempt()
    assert second.metadata.command.page_transfers[0].restore  # restore written tail
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}, written_tail_pages={'r':(1,)}))
    ready = hooks.begin_step(output())
    assert ready.can_schedule
    assert c.planners['r'].leases.pinned_ids() == {0, 1}
    hooks.finish_step()
    stats = hooks.runtime_stats()
    assert stats['leases_held'] == stats['transfers'] == 0 and stats['resident_pages'] == 2
    assert stats['blocked_steps'] == 2


def test_finished_request_is_freed_even_when_another_request_has_pending_transfers():
    c, _, hooks = binding(resident=())
    c.register_request('done', 1)
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    first = hooks.begin_step(output())
    hooks.finish_step()
    hooks.set_step_input(EngineSubmission(topk_indices={'r':[0]}))
    result = hooks.begin_step(output(finished={'done'}))
    assert result.reason == 'transfers_pending' and 'done' not in c.planners
    for transfer in first.metadata.command.page_transfers:
        c.complete_transfer(transfer.transfer_id)
