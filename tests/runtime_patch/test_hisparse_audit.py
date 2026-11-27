# SPDX-License-Identifier: Apache-2.0
"""Adversarial CPU regressions and audited protocol invariants."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.decode_step import prepare_decode_step, finish_decode_step
from vllm_hcu.hisparse.engine_glue import EngineResidencyGlue, EngineSubmission, RequestAdmission
from vllm_hcu.hisparse.engine_hooks import WorkerEngineHooks
from vllm_hcu.hisparse.index_convert import logical_to_global_indices
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.types import SparseKVOffloadCommand, SparseKVPageTransfer


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def coordinator(groups=1):
    return HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=4,
                                num_resident_groups=groups)


def test_batched_null_block_keeps_logical_topk_and_defers_until_restore():
    c = coordinator()
    engine = EngineResidencyGlue(c)
    result = engine.submit(EngineSubmission(admissions={'r': RequestAdmission(2)},
        batch_topk_indices=torch.tensor([[0, 1]]), req_id_per_token=torch.tensor([0]),
        request_ids=('r',), block_table=torch.tensor([[0, 0]])))
    assert not result.can_schedule
    assert result.global_ids.tolist() == [[-1, -1]]  # no physical rows yet
    assert result.metadata.blocked_pages == {'r': (0,)}
    transfer, = result.metadata.command.page_transfers
    assert transfer.restore
    engine.finish()
    c.complete_transfer(transfer.transfer_id)
    retry = engine.submit(EngineSubmission(batch_topk_indices=torch.tensor([[0, 1]]),
        req_id_per_token=torch.tensor([0]), request_ids=('r',),
        block_table=torch.tensor([[transfer.resident_block_ids[0], 0]])))
    assert retry.can_schedule
    engine.finish()


@pytest.mark.parametrize('prefill', [False, True])
def test_bad_submission_rolls_back_only_new_preemption_pins(prefill):
    c = coordinator()
    c.register_request('a', 2, resident_pages=(0,))
    c.register_request('b', 2)
    engine = EngineResidencyGlue(c)
    args = dict(prefill_seq_lens={'b': 99}) if prefill else dict(topk_indices={'b': [999]})
    with pytest.raises(ValueError):
        engine.submit(EngineSubmission(preempted_requests=('a',), **args))
    assert not c.outstanding_transfers and not c.planners['a'].pending
    assert not c.planners['a'].leases.pinned_ids()
    assert c.planners['a'].tracker.pages[0].state is PageState.RESIDENT
    retry = engine.submit(EngineSubmission())
    assert retry.metadata.command.page_transfers
    engine.finish(failed=True)


@pytest.mark.parametrize('dtype,offset', [(torch.uint8, 3), (torch.float16, 4)])
def test_paged_view_honors_nonzero_input_storage_offset(dtype, offset):
    base = torch.arange(128, dtype=torch.uint8)
    raw = base[16:16 + offset + 16 * dtype.itemsize]
    view = PagedCacheView.bind(raw, dtype=dtype, row_width=2, byte_offset=offset,
                              block_stride=4 * dtype.itemsize, num_blocks=2, block_size=2)
    expected = raw[offset:offset + 8 * dtype.itemsize].view(dtype).view(2, 2, 2)
    assert torch.equal(view.cache.view(torch.uint8), expected.view(torch.uint8))
    assert view.cache.data_ptr() == view.attention_cache.data_ptr() == raw.data_ptr() + offset


@pytest.mark.parametrize('stride', [True, 2.5])
def test_index_geometry_requires_integer_row_stride(stride):
    with pytest.raises(ValueError):
        logical_to_global_indices(torch.tensor([[0]]), torch.tensor([0]), torch.tensor([[1]]),
                                   block_size=2, block_stride_rows=stride)


def test_index_conversion_rejects_int64_address_overflow():
    with pytest.raises(ValueError, match='overflow'):
        logical_to_global_indices(torch.tensor([[0]]), torch.tensor([0]), torch.tensor([[2**62]]),
                                   block_size=2, block_stride_rows=2)


def test_duplicate_worker_batch_ids_rejected_before_any_copy():
    from vllm_hcu.hisparse.connector_meta import HiSparseConnectorMetadata

    hooks = WorkerEngineHooks(block_size=2, host_capacity=4)
    cache = torch.arange(12, dtype=torch.uint8).view(6, 2)
    original = cache.clone()
    hooks.register_kv_caches({'layer': cache})
    metadata = HiSparseConnectorMetadata.empty()
    metadata.command = SparseKVOffloadCommand([SparseKVPageTransfer(1, 0, (1,), True),
                                              SparseKVPageTransfer(1, 1, (2,), True)])
    try:
        with pytest.raises(ValueError, match='duplicate'):
            hooks.start_load_kv(metadata)
        assert torch.equal(cache, original)
        assert hooks.build_connector_worker_meta() is None
    finally:
        hooks.close()


def test_nonidentity_group_slots_copy_each_groups_actual_destination():
    c = coordinator(groups=2)
    # A reserved physical slot offsets group 1's IDs without changing logical pages.
    c.manager.resident_groups[1].allocate(('reserved', 0))
    c.register_request('r', 2)
    hosts = (torch.arange(16).view(8, 2), torch.arange(16).view(8, 2) + 100)
    residents = (torch.zeros(6, 2, dtype=torch.int64), torch.zeros(6, 2, dtype=torch.int64))
    step = prepare_decode_step(c, {'r': [0]})
    transfer, = step.transfers
    assert transfer.resident_block_ids[0] != transfer.resident_block_ids[1]
    finish_decode_step(step, host_cache=hosts, resident_cache=residents)
    for group, block in enumerate(transfer.resident_block_ids):
        assert torch.equal(residents[group][block * 2:block * 2 + 2], hosts[group][:2])
    assert c.planners['r'].tracker.pages[0].state is PageState.RESIDENT


def test_runtime_failure_in_later_group_preserves_authoritative_host_data():
    c = coordinator(groups=2)
    c.register_request('r', 2)
    hosts = (torch.ones(8, 2), torch.full((8, 2), 2.0))
    residents = (torch.zeros(6, 2), torch.zeros(6, 2, requires_grad=True))
    step = prepare_decode_step(c, {'r': [0]})
    with pytest.raises(RuntimeError):
        finish_decode_step(step, host_cache=hosts, resident_cache=residents)
    assert not c.outstanding_transfers and not c.planners['r'].leases.pinned_ids()
    assert c.planners['r'].tracker.pages[0].state is PageState.HOST
    assert all(('r', 0) not in p.page_to_slot for p in c.manager.resident_groups)
    assert bool((hosts[0] == 1).all()) and bool((hosts[1] == 2).all())


def test_preemption_copy_exception_unpins_and_allows_retry():
    c = coordinator()
    c.register_request('r', 2, resident_pages=(0,))
    host = torch.zeros(8, 2, requires_grad=True)
    resident = torch.ones(6, 2)
    engine = EngineResidencyGlue(c, host_cache=host, resident_cache=resident)
    engine.submit(EngineSubmission(preempted_requests=('r',)))
    with pytest.raises(RuntimeError):
        engine.finish()
    assert not c.outstanding_transfers
    assert not c.planners['r'].leases.pinned_ids()
    assert c.planners['r'].tracker.pages[0].state is PageState.RESIDENT
    engine.host_cache = host.detach()
    retry = engine.submit(EngineSubmission())
    assert retry.metadata.command.page_transfers
    engine.finish()
    assert torch.equal(engine.host_cache[:2], resident[2:4])


def test_flag_off_lifecycle_entry_points_ignore_poison_inputs(monkeypatch):
    from vllm_hcu.hisparse.prefill_stage import prepare_prefill_stage, finish_prefill_stage
    from vllm_hcu.hisparse.submission import TopKSubmitter, Deferred
    from vllm_hcu.hisparse.engine_hooks import SchedulerEngineHooks

    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    poison = object()
    c = coordinator()
    engine = EngineResidencyGlue(c)
    result = engine.submit(poison)
    assert result.submission is poison and not result.enabled
    assert engine.finish() == {}
    step = prepare_decode_step(poison, poison, kv_caches=poison)
    assert step.compact_caches is poison and step.remapped_topk_indices is poison
    assert finish_decode_step(step) == {}
    stage = prepare_prefill_stage(poison, poison, poison)
    assert finish_prefill_stage(stage) == {}
    hooks = SchedulerEngineHooks(c)
    hooks.admit(poison); hooks.free(poison)
    assert hooks.release_preempted(poison) is None
    assert hooks.runtime_stats() == {}
    worker = WorkerEngineHooks(block_size=2, host_capacity=4)
    worker.register_kv_caches(poison); worker.start_load_kv(poison)
    worker.save_kv_layer(poison)
    assert worker.runtime_stats() == {} and worker.build_connector_worker_meta() is None
    assert isinstance(TopKSubmitter(c).submit(poison), Deferred)
    assert not c.planners and not c.manager.host.page_to_slot


def test_imports_do_not_install_gather_or_touch_environment():
    import os
    import subprocess
    import sys

    script = '''
import os, sys, importlib
before = dict(os.environ)
for name in ('residency_planner', 'coordinator', 'manager_glue', 'decode_step',
             'engine_glue', 'engine_hooks', 'submission', 'device_adapter',
             'index_convert', 'prefill_stage', 'sparse_gather'):
    importlib.import_module('vllm_hcu.hisparse.' + name)
from vllm_hcu.hisparse import sparse_gather
assert not sparse_gather._HOST_SOURCES
assert before == dict(os.environ)
assert 'vllm_hcu.v1.attention.ops.flashmla' not in sys.modules
'''
    env = dict(os.environ)
    env.pop('VLLM_HCU_HISPARSE_RESIDENCY', None)
    subprocess.run([sys.executable, '-c', script], env=env, check=True, timeout=40)


def test_view_ignores_unrelated_slab_tail_bytes():
    raw = torch.arange(128, dtype=torch.uint8)
    view = PagedCacheView.bind(raw, dtype=torch.float16, row_width=2, byte_offset=4,
                              block_stride=16, num_blocks=3, block_size=2)
    assert view.attention_cache.shape == (5, 2, 2)
    assert torch.equal(view.attention_cache[4].view(torch.uint8), view.cache[2].view(torch.uint8))


def test_failed_planner_only_preemption_cancels_its_transfer_leases():
    c = coordinator()
    c.register_request('r', 1, resident_pages=(0,))
    engine = EngineResidencyGlue(c)
    engine.submit(EngineSubmission(preempted_requests=('r',)))
    engine.finish(failed=True)
    assert not c.outstanding_transfers and not c.planners['r'].leases.pinned_ids()
    retry = engine.submit(EngineSubmission())
    assert retry.metadata.command.page_transfers
    engine.finish(failed=True)
