# SPDX-License-Identifier: Apache-2.0
"""CPU integration through coordinator, connector metadata and page copies."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.connector_meta import (
    HiSparseConnector, HiSparseConnectorMetadata, HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata, _NoopConnectorWorker,
)
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.manager_glue import SlotCapacityError
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.types import SparseKVPageTransfer


def coordinator(capacity=2, host=8, workers=1):
    return HiSparseCoordinator(block_size=2, resident_capacity=capacity,
                               host_capacity=host, num_workers=workers)


def ack(c, meta):
    if meta.command:
        for t in meta.command.page_transfers:
            c.complete_transfer(t.transfer_id)


def test_host_resident_roundtrip_data_and_metadata(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    c = coordinator(capacity=1)
    c.register_request('r', 3)
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(c)
    worker = _NoopConnectorWorker()
    host = torch.arange(16 * 3, dtype=torch.int32).reshape(16, 3)
    resident = torch.zeros(4, 3, dtype=torch.int32)  # null + one usable block
    original = host.clone()

    def step(indices):
        meta = scheduler.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': indices}))
        if meta.command:
            worker.apply_transfers(host, resident, meta.command.page_transfers, kernel_block_size=2)
            scheduler.update_connector_output(SimpleNamespace(
                kv_connector_worker_meta=worker.build_connector_worker_meta()))
        return meta

    first = step([0])
    assert first.blocked_pages == {'r': (0,)}
    assert step([0]).blocked_pages == {}
    assert torch.equal(resident[2:4], original[:2])
    # Simulate newly written dirty KV before eviction.
    c.planners['r'].leases.acquire(0, step=3, dirty=True)
    resident[2:4].add_(100)
    c.release_lease('r', 0)
    spill = step([4])
    assert not spill.command.page_transfers[0].restore
    assert torch.equal(host[:2], original[:2] + 100)
    restore = step([4])
    assert restore.command.page_transfers[0].restore
    assert torch.equal(resident[2:4], original[4:6])
    assert step([4]).blocked_pages == {}
    step([0])  # spill page 2
    step([0])  # restore updated page 0
    assert torch.equal(resident[2:4], original[:2] + 100)
    assert not c.outstanding_transfers
    assert worker.build_connector_worker_meta() is None


def test_global_lru_evicts_unscheduled_request():
    c = coordinator()
    c.register_request('a', 2, resident_pages=(0,))
    c.register_request('b', 2, resident_pages=(0,))
    c.plan_step({'b': [0]})
    meta = c.plan_step({'b': [2]})
    t, = meta.command.page_transfers
    assert c.outstanding_transfers[t.transfer_id].request_id == 'a'
    assert not t.restore
    ack(c, meta)
    meta = c.plan_step({'b': [2]})
    assert meta.command.page_transfers[0].restore
    assert c.manager.resident.free_count == 0


def test_global_working_set_protected_and_tie_order_deterministic():
    def run(order):
        c = coordinator()
        for rid in order:
            c.register_request(rid, 2, resident_pages=(0,))
        meta = c.plan_step({'b': [0, 2]})
        t, = meta.command.page_transfers
        return c.outstanding_transfers[t.transfer_id].request_id
    assert run(['b', 'a']) == run(['a', 'b']) == 'a'


def test_global_capacity_validation_precedes_mutation():
    c = coordinator(capacity=1)
    c.register_request('a', 2)
    c.register_request('b', 2)
    with pytest.raises(SlotCapacityError):
        c.plan_step({'a': [0], 'b': [0]})
    assert c.step == 0 and not c.outstanding_transfers
    with pytest.raises(ValueError):
        c.plan_step({'a': [0], 'b': [999]})
    assert c.step == 0 and c.manager.resident.free_count == 1


def test_cross_request_lease_blocks_eviction():
    c = coordinator(capacity=1)
    c.register_request('a', 1, resident_pages=(0,))
    c.register_request('b', 1)
    c.planners['a'].leases.acquire(0, step=1)
    meta = c.plan_step({'b': [0]})
    assert meta.command is None and meta.blocked_pages == {'b': (0,)}
    c.release_lease('a', 0)
    assert c.plan_step({'b': [0]}).command is not None


def test_worker_ack_counts_wait_for_all_ranks():
    c = coordinator(capacity=1, workers=2)
    c.register_request('r', 1)
    meta = c.plan_step({'r': [0]})
    t, = meta.command.page_transfers
    c.update_spills({t.transfer_id: 1}, {t.transfer_id: 1})
    assert t.transfer_id in c.outstanding_transfers
    assert c.planners['r'].leases.is_pinned(0)
    c.update_spills({t.transfer_id: 1}, {t.transfer_id: 1})
    assert not c.outstanding_transfers
    assert c.plan_step({'r': [0]}).all_context_pages_resident
    c.update_spills({}, {t.transfer_id: 2})  # late acknowledgement is harmless


def test_free_defers_until_transfer_completion():
    c = coordinator(capacity=1)
    c.register_request('r', 2)
    meta = c.plan_step({'r': [0]})
    c.free('r')
    assert c.has_pending_work() and 'r' in c.planners
    with pytest.raises(RuntimeError):
        c.plan_step({'r': [0]})
    ack(c, meta)
    assert not c.planners and not c.has_pending_work()
    assert c.manager.host.free_count == 8
    assert c.manager.resident.free_count == 1
    c.free('unknown')
    assert not c.has_pending_work()


def test_free_defers_until_compute_lease_released():
    c = coordinator(capacity=1)
    c.register_request('r', 1, resident_pages=(0,))
    c.planners['r'].leases.acquire(0, step=1)
    c.free('r')
    assert 'r' in c.planners
    c.release_lease('r', 0)
    assert not c.planners


def test_import_reservations_prevent_other_allocation_and_release_on_finish():
    c = coordinator(host=4)
    c.size_import('import', 3)
    c.record_pending_host_import('import', 6)
    assert c.reserved_import_pages == 3
    with pytest.raises(SlotCapacityError):
        c.register_request('other', 2)
    assert 'other' not in c.planners
    c.register_request('import', 1)
    assert c.reserved_import_pages == 2
    with pytest.raises(RuntimeError, match='import'):
        c.plan_step({'import': [0]})
    c.finish_host_import('import', failed=False)
    assert c.reserved_import_pages == 0
    assert c.request_states['import'].valid_pages == {0, 1, 2}
    assert c.request_states['import'].ready_prefix_pages == 3
    assert c.plan_step({'import': [0]}).command.page_transfers[0].restore


def test_import_rejection_and_stale_admission_size():
    c = coordinator(host=2)
    c.size_import('rejected', 3)
    with pytest.raises(SlotCapacityError):
        c.record_pending_host_import('rejected', 6)
    assert c.reserved_import_pages == 0
    c.size_import('rejected', 1)
    c.record_pending_host_import('other', 2)
    assert c.imports.sized_import is None
    assert c.reserved_import_pages == 0
    c.finish_host_import('other', failed=False, restore=False)
    assert c.request_states['other'].copies_recorded_blocks == 1


@pytest.mark.parametrize('cancel', [False, True])
def test_failed_or_cancelled_import_releases_reservation(cancel):
    c = coordinator(host=2)
    c.size_import('r', 2)
    c.record_pending_host_import('r', 4)
    if cancel:
        c.free('r')
    else:
        c.finish_host_import('r', failed=True)
    assert c.reserved_import_pages == 0
    assert not c.imports.pending_imports and not c.has_pending_work()


def test_completed_restore_failure_can_be_retried():
    c = coordinator(capacity=1)
    c.register_request('r', 1)
    t, = c.plan_step({'r': [0]}).command.page_transfers
    c.complete_transfer(t.transfer_id, failed=True)
    assert c.planners['r'].tracker.pages[0].state is PageState.HOST
    assert c.plan_step({'r': [0]}).command.page_transfers[0].transfer_id > t.transfer_id


def test_scheduler_feature_gate_and_absent_topk(monkeypatch):
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(coordinator())
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY', raising=False)
    with pytest.raises(NotImplementedError):
        scheduler.build_connector_meta(object())
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    assert not scheduler.build_connector_meta(object()).has_work()
    scheduler.register_request(SimpleNamespace(req_id='r'))
    scheduler.coordinator.register_request('r', 1)
    scheduler.finish_request('r')
    assert not scheduler.coordinator.planners


def test_connector_constructs_coordinator_and_delegates(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=False),
        cache_config=SimpleNamespace(block_size=2), speculative_config=None,
    )
    conn = HiSparseConnector(config, KVConnectorRole.SCHEDULER, SimpleNamespace(
        hisparse_host_num_blocks=4, hisparse_host_block_stride=16,
        hisparse_resident_capacity=1))
    c = conn.connector_scheduler.coordinator
    c.register_request('r', 1)
    meta = conn.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [0]}))
    assert meta.command and conn.has_pending_push_work()
    t, = meta.command.page_transfers
    conn.update_connector_output(SimpleNamespace(kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(
        completed_transfer_counts={t.transfer_id: 1})))
    assert not conn.has_pending_push_work()
    conn.request_finished_all_groups(SimpleNamespace(req_id='r'), ())
    assert not c.planners
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    assert not conn.build_connector_meta(object()).has_work()


@pytest.mark.parametrize('bad', [
    SparseKVPageTransfer(2, 100, (1,), True),
    SparseKVPageTransfer(2, 0, (0,), True),
    SparseKVPageTransfer(2, 0, (), True),
])
def test_worker_preflights_entire_batch_before_copy(bad):
    worker = _NoopConnectorWorker()
    host = torch.ones(4, 2)
    resident = torch.zeros(4, 2)
    valid = SparseKVPageTransfer(1, 0, (1,), True)
    with pytest.raises(ValueError):
        worker.apply_transfers(host, resident, [valid, bad], kernel_block_size=2)
    assert not resident.any()
    assert worker.build_connector_worker_meta() is None


def test_worker_multigroup_and_aggregate_acknowledgements():
    workers = [_NoopConnectorWorker(), _NoopConnectorWorker()]
    host = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    t = SparseKVPageTransfer(1, 0, (2, 1), True)
    reports = []
    for worker in workers:
        resident = torch.zeros(6, 2)
        assert worker.apply_transfers(host, resident, [t], kernel_block_size=2,
                                      resident_source_index=1) == 2
        assert torch.equal(resident[2:4], host[:2])
        reports.append(worker.build_connector_worker_meta())
    assert reports[0].aggregate(reports[1]).completed_transfer_counts == {1: 2}


def test_metadata_empty_and_readiness_are_distinct():
    assert not HiSparseConnectorMetadata.empty().has_work()
    c = coordinator(capacity=1)
    c.register_request('r', 3, resident_pages=(0,))
    meta = c.plan_step({'r': [0]})
    assert meta.has_work() and meta.blocked_pages == {}
    assert not meta.all_context_pages_resident


def test_import_cannot_retain_stale_resident_copy():
    c = coordinator(capacity=1)
    c.register_request('r', 1, resident_pages=(0,))
    c.size_import('r', 1)
    with pytest.raises(RuntimeError, match='host-only'):
        c.record_pending_host_import('r', 2)
    assert not c.imports.pending_imports and c.reserved_import_pages == 0
    assert c.planners['r'].tracker.pages[0].state is PageState.RESIDENT


def test_topk_iterator_is_consumed_once_per_step():
    c = coordinator(capacity=1)
    c.register_request('r', 1)
    meta = c.plan_step({'r': iter([0, 1])})
    assert meta.command.page_transfers[0].restore
    assert meta.blocked_pages == {'r': (0,)}
