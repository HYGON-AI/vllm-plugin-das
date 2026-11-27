# SPDX-License-Identifier: Apache-2.0
"""Connector callback integration, CPU host views, ownership and metrics."""
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm_hcu.hisparse.connector_meta import HiSparseConnector, HiSparseConnectorMetadata
from vllm_hcu.hisparse.engine_hooks import WorkerEngineHooks, SchedulerEngineHooks
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.runtime import HiSparseHostPool
from vllm_hcu.hisparse.sparse_gather import (
    get_row_source, register_row_source, HostRowSource, build_compact_cache, clear_row_sources,
)
from vllm_hcu.hisparse.types import SparseKVOffloadCommand, SparseKVPageTransfer


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    clear_row_sources()
    yield
    clear_row_sources()


def connector(role, monkeypatch):
    pool = HiSparseHostPool()
    pool.allocate(512, pin=False)
    monkeypatch.setattr('vllm_hcu.hisparse.runtime.get_hisparse_host_pool', lambda *a: pool)
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=False),
                             cache_config=SimpleNamespace(block_size=2), speculative_config=None)
    cache_config = SimpleNamespace(hisparse_host_num_blocks=4, hisparse_host_block_stride=128,
                                    hisparse_resident_capacity=2)
    return HiSparseConnector(config, role, cache_config)


def request(rid='r', **kwargs):
    return SimpleNamespace(request_id=rid, hisparse_num_pages=4, **kwargs)


def meta(transfers):
    result = HiSparseConnectorMetadata.empty()
    result.command = SparseKVOffloadCommand(transfers)
    return result


def test_register_requests_host_views_lazily_without_changing_cache(monkeypatch):
    conn = connector(KVConnectorRole.WORKER, monkeypatch)
    cache = torch.arange(18, dtype=torch.uint8).reshape(6, 3)
    original = cache.clone()
    conn.register_kv_caches({'layer': cache})
    hooks = conn.worker_engine_hooks
    assert not hooks.host_views and get_row_source(cache) is None
    hooks.request_rows('layer', torch.arange(6))
    assert get_row_source(cache) is hooks.sources['layer']
    assert hooks.host_views['layer'].data_ptr() == conn.host_pool.backing.data_ptr()
    assert torch.equal(hooks.host_views['layer'][:6], original)
    assert torch.equal(cache, original)
    cache.zero_()
    scratch, indices, _ = build_compact_cache(cache, torch.tensor([[5, 1]]), get_row_source(cache))
    assert torch.equal(scratch[indices], original[torch.tensor([[5, 1]])])
    conn.shutdown()
    assert get_row_source(cache) is None


@pytest.mark.parametrize('dtype', [torch.uint8, torch.float32, torch.int64])
def test_byte_view_dtype_alignment(dtype):
    pool = SimpleNamespace(backing=torch.zeros(1024, dtype=torch.uint8))
    hooks = WorkerEngineHooks(block_size=2, host_capacity=4, host_pool=pool)
    caches = {'a': torch.ones(6, 3, dtype=torch.uint8), 'b': torch.arange(24).reshape(6, 4).to(dtype)}
    hooks.register_kv_caches(caches)
    assert hooks.host_views['b'].data_ptr() % caches['b'].element_size() == 0
    assert torch.equal(hooks.host_views['b'][:6], caches['b'])
    assert hooks.host_views['b'].untyped_storage().data_ptr() == pool.backing.data_ptr()
    hooks.close()


def test_re_registration_restores_prior_source_and_closes_only_owned_bindings():
    hooks = WorkerEngineHooks(block_size=2, host_capacity=4)
    a, b = torch.ones(6, 2), torch.zeros(6, 2)
    prior = HostRowSource(torch.tensor([1]), torch.full((1, 2), 3.0))
    register_row_source(a, prior)
    hooks.register_kv_caches({'a': a})
    hooks.register_kv_caches({'b': b})
    assert get_row_source(a) is prior and get_row_source(b) is hooks.sources['b']
    register_row_source(b, prior)
    hooks.close()
    assert get_row_source(b) is prior


def test_bad_registration_is_atomic():
    hooks = WorkerEngineHooks(block_size=2, host_capacity=4)
    cache = torch.ones(6, 2)
    hooks.register_kv_caches({'a': cache})
    previous = get_row_source(cache)
    with pytest.raises(ValueError, match='CPU'):
        hooks.register_kv_caches({'bad': object()})
    assert get_row_source(cache) is previous
    hooks.host_pool = SimpleNamespace(backing=torch.zeros(1, dtype=torch.uint8))
    with pytest.raises(ValueError, match='pool'):
        hooks.register_kv_caches({'a': cache})
    assert get_row_source(cache) is previous
    hooks.close()


def test_non_cpu_registration_rejected_without_device_conversion():
    hooks = WorkerEngineHooks(block_size=2, host_capacity=4)
    with pytest.raises(ValueError, match='CPU'):
        hooks.register_kv_caches({'a': torch.empty((6, 2), device='meta')})


def test_worker_register_load_save_and_ack_through_existing_api(monkeypatch):
    scheduler = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    worker = connector(KVConnectorRole.WORKER, monkeypatch)
    cache = torch.arange(18, dtype=torch.uint8).reshape(6, 3)
    worker.register_kv_caches({'layer': cache})
    worker.worker_engine_hooks.request_rows('layer', torch.tensor([4, 5]))
    scheduler.on_new_request(request())
    scheduler.update_state_after_alloc(request(), (), 0)
    output = SimpleNamespace(hisparse_step_topk_indices={'r': [4]}, hisparse_written_tail_pages={})
    metadata = scheduler.build_connector_meta(output)
    assert not metadata.can_schedule
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(None)
    assert torch.equal(cache[2:4], torch.tensor([[12, 13, 14], [15, 16, 17]], dtype=torch.uint8))
    report = worker.build_connector_worker_meta()
    scheduler.update_connector_output(SimpleNamespace(kv_connector_worker_meta=report))
    assert scheduler.runtime_stats()['transfers'] == 0
    assert scheduler.connector_scheduler.decode_step.finished
    ready = scheduler.build_connector_meta(output)
    assert ready.can_schedule
    cache[2:4].add_(5)
    worker.save_kv_layer('layer', cache)
    assert torch.equal(worker.worker_engine_hooks.host_views['layer'][4:6], cache[2:4])
    ids, values = get_row_source(cache).fetch(torch.tensor([2, 3]))
    assert ids.tolist() == [2, 3] and torch.equal(values, cache[2:4])
    scheduler.update_connector_output(SimpleNamespace(kv_connector_worker_meta=None))
    worker.shutdown()


def test_preemption_callback_copies_once_even_if_start_load_repeats(monkeypatch):
    worker = connector(KVConnectorRole.WORKER, monkeypatch)
    cache = torch.arange(18).reshape(6, 3)
    worker.register_kv_caches({'layer': cache})
    metadata = meta([SparseKVPageTransfer(1, 3, (1,), False)])
    worker.handle_preemptions(metadata)
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(None)
    assert worker.runtime_stats()['copied_rows'] == 2
    assert torch.equal(worker.worker_engine_hooks.host_views['layer'][6:8], cache[2:4])
    assert worker.build_connector_worker_meta().completed_transfer_counts == {1: 1}
    worker.start_load_kv(None)
    assert worker.build_connector_worker_meta() is None
    worker.shutdown()


def test_group_copy_reports_one_completion_after_all_layers(monkeypatch):
    worker = connector(KVConnectorRole.WORKER, monkeypatch)
    a, b = torch.arange(18).view(6, 3), torch.arange(18).view(6, 3) + 100
    worker.register_kv_caches({'a': a, 'b': b})
    worker.worker_engine_hooks.request_rows('a', torch.tensor([4, 5]))
    worker.worker_engine_hooks.request_rows('b', torch.tensor([4, 5]))
    worker.bind_connector_metadata(meta([SparseKVPageTransfer(7, 2, (1, 2), True)]))
    worker.start_load_kv(None)
    assert worker.runtime_stats()['copied_rows'] == 4
    assert worker.build_connector_worker_meta().completed_transfer_counts == {7: 1}
    worker.shutdown()


def test_invalid_later_transfer_does_not_copy_any_bytes(monkeypatch):
    worker = connector(KVConnectorRole.WORKER, monkeypatch)
    cache = torch.arange(18).view(6, 3)
    original = cache.clone()
    worker.register_kv_caches({'a': cache})
    worker.worker_engine_hooks.request_rows('a', torch.tensor([2, 3]))
    worker.bind_connector_metadata(meta([SparseKVPageTransfer(1, 1, (1,), True),
                                         SparseKVPageTransfer(2, 1, (99,), True)]))
    with pytest.raises(ValueError, match='range'):
        worker.start_load_kv(None)
    assert torch.equal(cache, original) and worker.build_connector_worker_meta() is None
    worker.shutdown()


def test_admission_uses_real_request_id_and_computed_prefix(monkeypatch):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    req = SimpleNamespace(request_id='native', num_computed_tokens=2)
    conn.on_new_request(req)
    blocks = SimpleNamespace(get_block_ids=lambda: ([1, 2, 3],))
    conn.update_state_after_alloc(req, blocks, 0)
    c = conn.connector_scheduler.coordinator
    assert len(c.planners['native'].tracker.pages) == 1  # lookahead is not initialized KV
    conn.update_state_after_alloc(req, blocks, 0)
    assert len(c.planners['native'].tracker.pages) == 1  # lookahead is not initialized KV  # idempotent admission


@pytest.mark.parametrize('all_groups', [False, True])
def test_request_finished_callbacks_free_host_slots(monkeypatch, all_groups):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    conn.update_state_after_alloc(request(hisparse_resident_pages=(0,)), (), 0)
    metadata = conn.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [0]},
                                                         hisparse_written_tail_pages={'r': [0]}))
    assert metadata.pinned_pages == {'r': (0,)}
    callback = conn.request_finished_all_groups if all_groups else conn.request_finished
    assert callback(request(), ()) == (False, None)
    c = conn.connector_scheduler.coordinator
    assert not c.planners and c.manager.host.free_count == 4


def test_standard_finished_ids_field_frees_without_mutating_output(monkeypatch):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    conn.update_state_after_alloc(request(), (), 0)
    output = SimpleNamespace(finished_req_ids={'r'}, preempted_req_ids=None)
    conn.build_connector_meta(output)
    assert output.finished_req_ids == {'r'}
    assert conn.runtime_stats()['requests'] == 0
    conn.update_connector_output(SimpleNamespace(kv_connector_worker_meta=None))


def test_standard_preemption_field_releases_compute_lease(monkeypatch):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    conn.update_state_after_alloc(request(hisparse_resident_pages=(0,)), (), 0)
    conn.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [0]},
                                            hisparse_written_tail_pages={'r': [0]}))
    metadata = conn.build_connector_meta(SimpleNamespace(preempted_req_ids={'r'}, finished_req_ids=set()))
    assert not metadata.can_schedule and metadata.command
    stats = conn.runtime_stats()
    assert stats['spilling_pages'] == 1 and stats['leases_held'] == 1  # transfer pin only
    assert stats['blocked_steps'] == 1


def test_scheduler_stats_snapshot_and_blocked_count(monkeypatch):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    conn.update_state_after_alloc(request(hisparse_resident_pages=(0,)), (), 0)
    before = conn.runtime_stats()
    assert before['resident_pages'] == 1 and before['host_pages'] == 3
    assert before['resident_slots'] == (1,) and before['leases_held'] == 0
    meta1 = conn.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [2]},
                                                      hisparse_written_tail_pages={'r': [0]}))
    stats = conn.runtime_stats()
    assert stats['resident_pages'] == 1 and stats['host_pages'] == 2
    assert stats['restoring_pages'] == stats['transfers'] == stats['blocked_steps'] == 1
    assert stats['leases_held'] == 2  # tail compute + restoration
    assert before['transfers'] == 0  # snapshot is detached
    c = conn.connector_scheduler.coordinator
    tid = meta1.command.page_transfers[0].transfer_id
    conn.update_connector_output(SimpleNamespace(kv_connector_worker_meta=None))
    c.complete_transfer(tid)
    assert conn.runtime_stats()['leases_held'] == 0


def test_worker_stats_snapshot(monkeypatch):
    conn = connector(KVConnectorRole.WORKER, monkeypatch)
    conn.register_kv_caches({'a': torch.zeros(6, 3)})
    assert conn.runtime_stats() == dict(registered_layers=1, host_rows=0, copied_rows=0,
                                      completed_transfers=0, GPU_to_CPU_bytes=0, CPU_to_GPU_bytes=0)
    conn.shutdown()


def test_all_flag_off_callbacks_preserve_default_noop(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    scheduler = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    worker = connector(KVConnectorRole.WORKER, monkeypatch)
    called = []
    monkeypatch.setattr(worker, '_run_host_tier_selftest', lambda cache: called.append(cache))
    cache = torch.arange(12).view(6, 2)
    original = cache.clone()
    mapping = {'a': cache}
    worker.register_kv_caches(mapping)
    assert called == [mapping] and torch.equal(cache, original) and get_row_source(cache) is None
    scheduler.update_state_after_alloc()
    worker.save_kv_layer()
    scheduler.on_new_request(object())
    scheduler.update_state_after_alloc(object(), object(), 0)
    assert not scheduler.build_connector_meta(object()).has_work()
    worker.start_load_kv(None)
    worker.handle_preemptions(object())
    worker.save_kv_layer('a', cache)
    assert worker.build_connector_worker_meta() is None
    assert scheduler.request_finished(object(), ()) == (False, None)
    assert worker.runtime_stats() == scheduler.runtime_stats() == {}


def test_hook_flag_off_does_not_access_input(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    worker = WorkerEngineHooks(block_size=2, host_capacity=4)
    worker.register_kv_caches({'bad': object()})
    assert worker.caches == {} and worker.runtime_stats() == {}
    hooks = SchedulerEngineHooks(None)
    value = object()
    assert hooks.prepare(value).submission is value
    assert hooks.runtime_stats() == {} and hooks.release_preempted(value) is None


def test_matrix_runner_dry_run_records_exact_grid_and_flags(tmp_path):
    import csv
    import json
    from pathlib import Path
    import subprocess

    runner = Path(__file__).parents[2] / 'night_hisparse_matrix2.sh'
    target = tmp_path / 'matrix'
    subprocess.run([str(runner), '--model', '/unused-model', '--dry-run', '--repeats', '1',
                    '--vllm-bin', '/never-run-this', '--bench-arg=--trust-remote-code', '--output-dir', str(target)],
                   check=True, capture_output=True, text=True)
    rows = list(csv.DictReader((target / 'matrix.csv').open()))
    assert len(rows) == 18 and {r['status'] for r in rows} == {'dry_run'}
    assert {(int(r['gpu_kib']), int(r['host_gib'])) for r in rows} == {
        (g, h) for g in (4194304, 8388608, 12582912) for h in (12, 8, 4)}
    for row in rows:
        command = json.loads((Path(row['artifact_dir']) / 'commands.json').read_text())
        assert command['env']['VLLM_HCU_HISPARSE_KV_CACHE_BYTES'] == str(int(row['gpu_kib']) * 1024)
        assert command['env']['VLLM_HCU_HISPARSE_RESIDENCY'] == str(int(row['mode'] == 'on'))
        assert command['env']['VLLM_PLUGINS'] == 'hcu,hcu_model,hcu_ops'
        bench = command['benchmark']
        assert bench[bench.index('--random-range-ratio') + 1] == '0.0'
        assert '--trust-remote-code' in bench
        config = json.loads(command['server'][command['server'].index('--kv-transfer-config') + 1])
        children = config['kv_connector_extra_config']['connectors']
        assert [c['kv_connector'] for c in children] == ['DecodeBenchConnector', 'HiSparseConnector']


def test_greedy_runner_dry_run_has_no_decodebench(tmp_path):
    import json
    from pathlib import Path
    import subprocess

    runner = Path(__file__).parents[2] / 'night_hisparse_matrix2.sh'
    target = tmp_path / 'greedy'
    subprocess.run([str(runner), '--model', '/unused-model', '--phase', 'greedy', '--dry-run',
                    '--gpu-kib', '12582912', '--host-gib', '4', '--repeats', '1',
                    '--output-dir', str(target)], check=True, capture_output=True, text=True)
    commands = list(target.glob('*/commands.json'))
    assert len(commands) == 2
    for path in commands:
        content = json.loads(path.read_text())
        assert content['benchmark'] is None
        assert 'DecodeBenchConnector' not in content['server'][content['server'].index('--kv-transfer-config') + 1]


def test_existing_match_callback_defers_admission_for_blocked_request(monkeypatch):
    conn = connector(KVConnectorRole.SCHEDULER, monkeypatch)
    conn.update_state_after_alloc(request(), (), 0)
    conn.build_connector_meta(SimpleNamespace(hisparse_step_topk_indices={'r': [0]}))
    assert conn.get_num_new_matched_tokens(request(), 0) == (None, False)
    c = conn.connector_scheduler.coordinator
    for tid in list(c.outstanding_transfers):
        c.complete_transfer(tid)
    assert conn.get_num_new_matched_tokens(request(), 0) == (0, None)


def test_worker_combines_hook_and_explicit_reference_completions(monkeypatch):
    conn = connector(KVConnectorRole.WORKER, monkeypatch)
    cache = torch.arange(18).view(6, 3)
    conn.register_kv_caches({'layer': cache})
    conn.worker_engine_hooks.request_rows('layer', torch.tensor([4, 5]))
    conn.bind_connector_metadata(meta([SparseKVPageTransfer(1, 2, (1,), True)]))
    conn.start_load_kv(None)
    conn.apply_transfers(conn.worker_engine_hooks.host_views['layer'], cache,
                         [SparseKVPageTransfer(99, 0, (2,), True)], kernel_block_size=2)
    assert conn.build_connector_worker_meta().completed_transfer_counts == {1: 1, 99: 1}
    assert conn.build_connector_worker_meta() is None
    conn.shutdown()
