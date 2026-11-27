# SPDX-License-Identifier: Apache-2.0
"""Actual allocator ownership with existing CPU WorkerIntegration copies."""
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.connector_meta import (
    HiSparseConnectorMetadata, HiSparseConnector, HiSparseConnectorWorkerMetadata,
)
from vllm_hcu.hisparse.engine_hooks import SchedulerEngineHooks
from vllm_hcu.hisparse.integration.gpu_block_reclaim import (
    GpuBlockReclaimer, ReclaimCompatibilityError,
)
from vllm_hcu.hisparse.integration.manager_patch import bind_resident_blocks
from vllm_hcu.hisparse.integration.worker_patch import WorkerIntegration
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.types import SparseKVOffloadCommand
from vllm_hcu.patch.platform.framework_opt.patch_hisparse_gpu_block_reclaim import bind_scheduler


@dataclass
class Block:
    block_id: int
    ref_cnt: int = 0
    is_null: bool = False
    block_hash: object = None


class Pool:
    enable_caching = False

    def __init__(self, count):
        self.null_block = Block(0, is_null=True)
        self.queue = deque(Block(i) for i in range(1, count + 1))
        self.events = []
        self.fail = None

    def get_num_free_blocks(self):
        return len(self.queue)

    def get_new_blocks(self, n):
        if n > len(self.queue):
            raise ValueError('out of blocks')
        result = [self.queue.popleft() for _ in range(n)]
        for b in result:
            assert b.ref_cnt == 0
            b.ref_cnt = 1
        self.events.append(('alloc', tuple(b.block_id for b in result)))
        return result

    def free_blocks(self, blocks):
        blocks = tuple(blocks)
        if self.fail == 'before':
            raise RuntimeError('free failed before')
        for b in blocks:
            assert b.ref_cnt == 1 and not b.is_null
            b.ref_cnt -= 1
            self.queue.appendleft(b)
        self.events.append(('free', tuple(b.block_id for b in blocks)))
        if self.fail == 'after':
            raise RuntimeError('free failed after')

    def touch(self, blocks):
        for b in blocks:
            self.queue.remove(b)
            b.ref_cnt += 1


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def setup(groups=1, ranks=1, pages=2):
    count = groups * 2
    pool = Pool(count)
    managers, cfg = [], []
    for g in range(groups):
        blocks = pool.get_new_blocks(2) + [pool.null_block] * (pages - 2)
        managers.append(NS(block_pool=pool, req_to_blocks={'r': blocks}))
        cfg.append(NS(layer_names=[f'layer{g}'], is_eagle_group=False,
                      kv_cache_spec=NS(cache_dtype_str='fp8_ds_mla', block_size=2)))
    km = NS(block_pool=pool, coordinator=NS(single_type_managers=managers,
                                           kv_cache_config=NS(kv_cache_groups=cfg)))
    km.get_block_ids = lambda rid: tuple([b.block_id for b in m.req_to_blocks[rid]] for m in managers)
    c = HiSparseCoordinator(block_size=2, resident_capacity=count,
                           host_capacity=8, num_resident_groups=groups, num_workers=ranks)
    c.register_request('r', pages)
    bind_resident_blocks(c, 'r', km.get_block_ids('r'))
    workers, caches = [], []
    for rank in range(ranks):
        w = WorkerIntegration(block_size=2, host_capacity=8)
        cache = {f'layer{g}': torch.arange((count + 1) * 6, dtype=torch.uint8).reshape(-1, 3)
                 + (rank * 31 + g * 7) for g in range(groups)}
        w.register_kv_caches(cache)
        w.set_layer_groups({f'layer{g}': g for g in range(groups)})
        # Explicitly initialized host-only pages, as required by admission.
        for name in cache:
            host = w._host(name)
            for page in range(2, pages):
                slot = c.manager.host.page_to_slot['r', page]
                host[slot * 2:slot * 2 + 2].fill_(70 + rank)
                w._valid_host[name].update(range(slot * 2, slot * 2 + 2))
        workers.append(w)
        caches.append(cache)
    worker_tables = [dict(enumerate(zip(*km.get_block_ids('r')))) for _ in workers]
    quiet = [True]
    publications = []

    def publish(rid, page, ids):
        publications.append((page, ids))
        pool.events.append(('table', ids))
        for table, worker in zip(worker_tables, workers):
            old = table[page]
            table[page] = ids
            # Physical HostRowSource aliases must disappear before reuse.
            for name, group in worker.layer_groups.items():
                rows = range(old[group] * 2, old[group] * 2 + 2)
                for row in rows:
                    worker._row_maps[name].pop(row, None)
                worker._publish(name)

    r = GpuBlockReclaimer(c, pool)
    r.bind_manager(km, group_indices=tuple(range(groups)), publish=publish, quiescent=lambda: quiet[0])
    return NS(c=c, r=r, km=km, pool=pool, workers=workers, caches=caches,
              tables=worker_tables, quiet=quiet, publications=publications)


def transfer_copy(s, transfers):
    metadata = HiSparseConnectorMetadata.empty()
    metadata.command = SparseKVOffloadCommand(list(transfers))
    for worker in s.workers:
        worker.start_load_kv(metadata)


def ack(s):
    report = None
    for worker in s.workers:
        one = worker.build_connector_worker_meta()
        if one is not None:
            report = report.aggregate(one) if report else one
    if report:
        s.c.update_spills(report.enqueued_transfer_counts, report.completed_transfer_counts)


def spill_one(s, page=0):
    p = s.c.planners['r']
    t = p.start_transfer(page, restore=False)
    s.c._record_transfer(p, t)
    return t


@pytest.mark.parametrize('groups,ranks', [(1, 1), (2, 1), (2, 2)])
def test_spill_free_reuse_restore_byte_equal(groups, ranks):
    s = setup(groups, ranks)
    t = spill_one(s)
    original = [{name: cache[t.resident_block_ids[g] * 2:t.resident_block_ids[g] * 2 + 2].clone()
                 for name, cache in caches.items() for g in [int(name[-1])]} for caches in s.caches]
    assert s.r.has_pending_block_frees()
    assert s.pool.get_num_free_blocks() == 0
    transfer_copy(s, [t])
    assert s.pool.get_num_free_blocks() == 0  # copy alone is not scheduler ACK
    ack(s)
    assert s.pool.get_num_free_blocks() == groups
    assert s.km.get_block_ids('r')[0][0] == 0
    assert all(table[0] == (0,) * groups for table in s.tables)
    assert s.c.planners['r'].tracker.pages[0].state is PageState.HOST
    assert s.r.pages['r', 0].released
    table_event = s.pool.events.index(('table', (0,) * groups))
    free_event = next(i for i, e in enumerate(s.pool.events) if e[0] == 'free')
    assert table_event < free_event
    with pytest.raises(ReclaimCompatibilityError, match='restore selected'):
        s.r.require_resident('r', [0])
    # A foreign owner now overwrites the old GPU block. Restore must allocate
    # from the authoritative pool, not from the planner's freed-slot heap.
    foreign = s.pool.get_new_blocks(groups)
    for cache in s.caches:
        for name, rows in cache.items():
            block = t.resident_block_ids[int(name[-1])]
            rows[block * 2:block * 2 + 2].fill_(255)
    t2 = spill_one(s, 1)
    transfer_copy(s, [t2]); ack(s)
    restore = s.c.plan_step({'r': [0]}).command.page_transfers
    assert all(x.restore for x in restore)
    assert restore[0].resident_block_ids != t.resident_block_ids
    assert s.km.get_block_ids('r')[0][0] == 0  # H2D not complete
    transfer_copy(s, restore); ack(s)
    s.r.require_resident('r', [0])
    for rank, cache in enumerate(s.caches):
        for name, rows in cache.items():
            block = s.km.get_block_ids('r')[int(name[-1])][0]
            assert torch.equal(rows[block * 2:block * 2 + 2], original[rank][name])
    assert s.r.free_blocks_count == groups * 2
    assert all(b.ref_cnt == 1 for b in foreign)
    # Duplicate completion cannot double-free a reused physical block.
    s.c.complete_transfer(t.transfer_id)
    assert all(b.ref_cnt == 1 for b in foreign)
    assert not s.r.has_pending_block_frees()
    for worker in s.workers:
        assert worker.runtime_stats()['GPU_to_CPU_bytes'] == groups * 12
        assert worker.runtime_stats()['CPU_to_GPU_bytes'] == groups * 6


def test_no_early_free_all_rank_completion_and_lease():
    s = setup(ranks=2)
    t = spill_one(s)
    with pytest.raises(ReclaimCompatibilityError, match='every worker'):
        s.c.complete_transfer(t.transfer_id)
    transfer_copy(s, [t])
    s.c.update_spills({}, {t.transfer_id: 1})
    assert s.pool.get_num_free_blocks() == 0
    # An external owner was already pinned before the completion boundary.
    s.c.planners['r'].leases._pins[0] += 1
    s.c.update_spills({}, {t.transfer_id: 1})
    assert s.pool.get_num_free_blocks() == 0
    s.c.release_lease('r', 0)
    SchedulerEngineHooks(s.c).finish()
    assert s.pool.get_num_free_blocks() == 1


def test_lru_lease_and_capacity_pressure():
    s = setup(pages=3)
    p = s.c.planners['r']
    p.tracker.touch(0, 1); p.tracker.touch(1, 2)
    p.leases.acquire(0, step=1)
    meta = s.c.plan_step({'r': [4]})
    assert len(meta.command.page_transfers) == 1
    t = meta.command.page_transfers[0]
    assert t.resident_block_ids == (2,)  # older page 0 is leased
    transfer_copy(s, [t]); ack(s)
    assert s.pool.get_num_free_blocks() == 1
    restore = s.c.plan_step({'r': [4]}).command.page_transfers
    transfer_copy(s, restore); ack(s)
    s.r.require_resident('r', [2])
    assert s.km.get_block_ids('r')[0][0] == 1  # leased block retained


@pytest.mark.parametrize('when', ['before', 'after'])
def test_free_failure_rolls_back_tables_pool_and_pending(when):
    s = setup()
    t = spill_one(s)
    transfer_copy(s, [t])
    s.pool.fail = when
    with pytest.raises(RuntimeError, match='free failed'):
        ack(s)
    assert s.km.get_block_ids('r')[0][0] == 1
    assert s.tables[0][0] == (1,)
    assert s.pool.get_num_free_blocks() == 0
    assert s.c.planners['r'].tracker.pages[0].state is PageState.SPILLING
    assert t.transfer_id in s.c.outstanding_transfers
    s.pool.fail = None
    s.r.drain_completed()  # same verified completion; no second D2H needed
    assert s.pool.get_num_free_blocks() == 1


def test_failed_restore_releases_reservation_without_publishing():
    s = setup()
    t = spill_one(s); transfer_copy(s, [t]); ack(s)
    restore = s.c.plan_step({'r': [0]}).command.page_transfers[0]
    s.c.complete_transfer(restore.transfer_id, failed=True)
    assert s.pool.get_num_free_blocks() == 1
    assert s.km.get_block_ids('r')[0][0] == 0
    assert not s.r.reservations
    retry = s.c.plan_step({'r': [0]}).command.page_transfers
    transfer_copy(s, retry); ack(s)
    s.r.require_resident('r', [0])


def test_table_publication_failure_never_frees_blocks():
    s = setup()
    t = spill_one(s); transfer_copy(s, [t])
    publish = s.r.publish
    def fail(rid, page, ids):
        if ids == (0,):
            raise RuntimeError('worker table failed')
        publish(rid, page, ids)
    s.r.publish = fail
    with pytest.raises(RuntimeError, match='worker table'):
        ack(s)
    assert s.pool.get_num_free_blocks() == 0
    assert s.km.get_block_ids('r')[0][0] == 1
    assert not s.r.pages


@pytest.mark.parametrize('problem', ['caching', 'shared', 'hashed', 'busy'])
def test_unsafe_reclamation_is_rejected(problem):
    s = setup()
    if problem == 'caching':
        s.pool.enable_caching = True
        with pytest.raises(ReclaimCompatibilityError, match='prefix caching'):
            GpuBlockReclaimer(s.c, s.pool).bind_manager(
                s.km, group_indices=(0,), publish=s.r.publish, quiescent=lambda: True)
        return
    t = spill_one(s); transfer_copy(s, [t])
    block = s.km.coordinator.single_type_managers[0].req_to_blocks['r'][0]
    if problem == 'shared': block.ref_cnt = 2
    elif problem == 'hashed': block.block_hash = 'APC'
    else: s.quiet[0] = False
    with pytest.raises(ReclaimCompatibilityError): ack(s)
    assert s.pool.get_num_free_blocks() == 0


def test_empty_batch_and_idempotent_binding():
    s = setup()
    s.c.update_spills({}, {})
    s.r.drain_completed()
    s.r.require_resident('r', [])
    s.r.bind_manager(s.km, group_indices=(0,), publish=s.r.publish, quiescent=lambda: True)
    assert s.pool.get_num_free_blocks() == 0
    assert not s.r.has_pending_block_frees()


def test_connector_pool_injection_delayed_finish_and_actual_free():
    from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler
    s = setup()
    connector = HiSparseConnector.__new__(HiSparseConnector)
    connector.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    connector.connector_scheduler.bind_coordinator(s.c)
    connector.bind_gpu_block_pool(s.pool)
    injected = connector.gpu_block_reclaimer
    connector.bind_gpu_block_pool(s.pool)
    assert connector.gpu_block_reclaimer is injected
    with pytest.raises(RuntimeError, match='cannot replace'):
        connector.bind_gpu_block_pool(Pool(2))
    assert connector.gpu_block_pool is s.pool
    connector.bind_gpu_block_manager(s.km, group_indices=(0,), publish=s.r.publish,
                                     quiescent=lambda: s.quiet[0])
    t = spill_one(s)
    assert connector.has_pending_block_frees()
    assert connector.request_finished_all_groups(NS(request_id='r'), ([1, 2],)) == (True, None)
    assert s.pool.get_num_free_blocks() == 0
    transfer_copy(s, [t])
    report = s.workers[0].build_connector_worker_meta()
    output = NS(kv_connector_worker_meta=report, finished_sending=None)
    connector.update_connector_output(output)
    assert output.finished_sending == {'r'}
    assert s.pool.get_num_free_blocks() == 2
    assert s.km.get_block_ids('r') == ([0, 0],)
    assert not s.c.planners
    assert not connector.has_pending_block_frees()


def test_finished_request_waits_for_quiescence_and_releases_host_reservation():
    from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler
    s = setup()
    connector = HiSparseConnector.__new__(HiSparseConnector)
    connector.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    connector.connector_scheduler.bind_coordinator(s.c)
    connector.bind_gpu_block_pool(s.pool)
    connector.bind_gpu_block_manager(s.km, group_indices=(0,), publish=s.r.publish,
                                     quiescent=lambda: s.quiet[0])
    r = connector.gpu_block_reclaimer
    assert r.reserve_capacity('r', 5)
    s.quiet[0] = False
    assert connector.request_finished_all_groups(NS(request_id='r'), ([1, 2],)) == (True, None)
    assert s.pool.get_num_free_blocks() == 0 and r.host_reservations == {'r': 5}
    output = NS(kv_connector_worker_meta=None, finished_sending=None)
    connector.update_connector_output(output)
    assert output.finished_sending is None
    s.quiet[0] = True
    connector.update_connector_output(output)
    assert output.finished_sending == {'r'}
    assert not r.host_reservations and not s.c.planners
    assert s.pool.get_num_free_blocks() == 2


def test_restore_copy_failure_does_not_publish_or_complete(monkeypatch):
    s = setup()
    t = spill_one(s); transfer_copy(s, [t]); ack(s)
    restore = s.c.plan_step({'r': [0]}).command.page_transfers[0]
    desc = s.workers[0].layers['layer0']
    original_write = desc.write
    fail_once = [True]
    def write(ids, values):
        original_write(ids, values)
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError('H2D failed')
    monkeypatch.setattr(desc, 'write', write)
    with pytest.raises(RuntimeError, match='H2D'):
        transfer_copy(s, [restore])
    assert s.workers[0].build_connector_worker_meta() is None
    assert s.km.get_block_ids('r')[0][0] == 0
    assert restore.transfer_id in s.c.outstanding_transfers
    s.c.complete_transfer(restore.transfer_id, failed=True)
    assert s.pool.get_num_free_blocks() == 1
    assert s.workers[0].runtime_stats()['CPU_to_GPU_bytes'] == 0


@pytest.mark.parametrize('kind', ['mixed', 'indexer', 'draft'])
def test_binding_rejects_nonexclusive_sparse_groups(kind):
    s = setup()
    group = s.km.coordinator.kv_cache_config.kv_cache_groups[0]
    if kind == 'mixed': group.kv_cache_spec.cache_dtype_str = 'mamba'
    elif kind == 'indexer': group.layer_names = ['indexer.k_cache']
    else: group.is_eagle_group = True
    with pytest.raises(ReclaimCompatibilityError, match='only target sparse MLA'):
        GpuBlockReclaimer(s.c, s.pool).bind_manager(
            s.km, group_indices=(0,), publish=s.r.publish, quiescent=lambda: True)


def scheduler_fixture(s):
    conn = NS(gpu_block_reclaimer=s.r,
              bind_gpu_block_manager=lambda *a, **kw: None)
    req = NS(request_id='r', num_computed_tokens=4, num_in_flight_tokens=0)
    scheduler = NS(scheduler_config=NS(async_scheduling=False), use_v2_model_runner=False,
                   requests={'r': req}, kv_cache_manager=s.km,
                   vllm_config=NS(model_config=NS(enforce_eager=True)))
    scheduler.schedule = lambda: NS(num_scheduled_tokens={'r': 1}, kv_connector_metadata=None)
    scheduler._make_cached_request_data = lambda: NS(req_ids=['r'], new_block_ids=[None],
                                                     resumed_req_ids=set())
    scheduler._preempt_request = lambda *a: None
    return scheduler, conn, req


def test_scheduler_full_table_replacement_computed_tokens_and_kernel_gate():
    s = setup()
    scheduler, conn, req = scheduler_fixture(s)
    assert bind_scheduler(scheduler, conn, group_indices=(0,), publish=s.r.publish,
                          required_pages=lambda: {'r': [0]})
    assert not bind_scheduler(scheduler, conn, group_indices=(0,), publish=s.r.publish,
                              required_pages=lambda: {'r': [0]})
    t = spill_one(s); transfer_copy(s, [t]); ack(s)
    data = scheduler._make_cached_request_data()
    assert data.new_block_ids == [([0, 2],)]
    assert data.resumed_req_ids == {'r'}
    assert req.num_computed_tokens == 4
    with pytest.raises(ReclaimCompatibilityError, match='restore selected'):
        scheduler.schedule()
    with pytest.raises(RuntimeError, match='detach'):
        scheduler._preempt_request(req)
    restore = s.c.plan_step({'r': [0]}).command.page_transfers
    transfer_copy(s, restore); ack(s)
    assert scheduler.schedule().num_scheduled_tokens == {'r': 1}


@pytest.mark.parametrize('v2,async_', [(True, False), (False, True)])
def test_scheduler_bridge_refuses_unsupported_runners(v2, async_):
    s = setup(); scheduler, conn, _ = scheduler_fixture(s)
    scheduler.use_v2_model_runner = v2
    scheduler.scheduler_config.async_scheduling = async_
    with pytest.raises(RuntimeError, match='synchronous V1'):
        bind_scheduler(scheduler, conn, group_indices=(0,), publish=s.r.publish, required_pages=lambda: {})


def test_scheduler_bridge_refuses_graphs():
    s = setup(); scheduler, conn, _ = scheduler_fixture(s)
    scheduler.vllm_config.model_config.enforce_eager = False
    with pytest.raises(RuntimeError, match='enforce_eager'):
        bind_scheduler(scheduler, conn, group_indices=(0,), publish=s.r.publish, required_pages=lambda: {})


def test_registered_platform_callbacks_include_reclaim_and_capacity():
    from vllm_hcu.patch.platform import platform_framework_callback_names
    callbacks = dict(platform_framework_callback_names())
    assert callbacks['platform.framework_opt.hisparse_gpu_block_reclaim'] == 'vllm.v1.core.sched.scheduler'
    assert callbacks['platform.framework_opt.hisparse_capacity'] == 'vllm.v1.core.kv_cache_utils'


@pytest.mark.parametrize('groups,ranks', [(1, 1), (2, 2)])
def test_synchronous_runtime_publishes_every_worker_and_consumes_gate(groups, ranks):
    from vllm_hcu.hisparse.integration.reclaim_runtime import SynchronousReclaimRuntime
    s = setup(groups=groups, ranks=ranks, pages=3)
    scheduler, connector, _ = scheduler_fixture(s)
    connector.connector_scheduler = NS(coordinator=s.c)
    runtime = SynchronousReclaimRuntime(scheduler, connector, workers=s.workers,
                                        group_indices=tuple(range(groups)))
    # Use the concrete worker publisher, including physical-alias invalidation.
    s.r.publish = runtime.publish
    bind_scheduler(scheduler, connector, group_indices=runtime.group_indices,
                   publish=runtime.publish, required_pages=runtime.required_pages)
    assert runtime.prepare({'r': [4]})
    assert scheduler.schedule().num_scheduled_tokens == {'r': 1}
    with pytest.raises(RuntimeError, match='top-k is unavailable'):
        scheduler.schedule()
    for worker in s.workers:
        assert worker.reclaim_block_tables['r'][0] == (0,) * groups
        assert worker.reclaim_block_tables['r'][2] == tuple(g[2] for g in s.km.get_block_ids('r'))
        for name, group in worker.layer_groups.items():
            old_block = 1 + group * 2
            if old_block not in worker.reclaim_block_tables['r'][2]:
                assert old_block * 2 not in worker._row_maps[name]
    assert not s.c.outstanding_transfers
    assert not any(p.leases.pinned_ids() for p in s.c.planners.values())


def test_second_spill_refreshes_host_after_resident_write():
    s = setup()
    t = spill_one(s); transfer_copy(s, [t]); ack(s)
    restore = s.c.plan_step({'r': [0]}).command.page_transfers
    transfer_copy(s, restore); ack(s)
    block = s.km.get_block_ids('r')[0][0]
    s.caches[0]['layer0'][block * 2:(block + 1) * 2].fill_(137)
    t = spill_one(s); transfer_copy(s, [t]); ack(s)
    host = s.workers[0].host_views['layer0']
    assert torch.all(host[t.host_block_id * 2:(t.host_block_id + 1) * 2] == 137)


def test_runtime_retries_later_worker_failure_without_losing_earlier_ack(monkeypatch):
    from vllm_hcu.hisparse.integration.reclaim_runtime import SynchronousReclaimRuntime
    s = setup(ranks=2, pages=3)
    scheduler, connector, _ = scheduler_fixture(s)
    connector.connector_scheduler = NS(coordinator=s.c)
    runtime = SynchronousReclaimRuntime(scheduler, connector, workers=s.workers, group_indices=(0,))
    s.r.publish = runtime.publish
    original = s.workers[1].start_load_kv
    def fail(metadata):
        raise RuntimeError('second rank copy failed')
    monkeypatch.setattr(s.workers[1], 'start_load_kv', fail)
    with pytest.raises(RuntimeError, match='second rank'):
        runtime.prepare({'r': [4]})
    assert s.pool.get_num_free_blocks() == 0
    assert s.workers[0]._completed  # ACK was retained, not consumed and lost
    monkeypatch.setattr(s.workers[1], 'start_load_kv', original)
    assert runtime.prepare({'r': [4]})
    assert not s.c.outstanding_transfers
    assert all(w.runtime_stats()['GPU_to_CPU_bytes'] == 6 for w in s.workers)
    s.r.require_resident('r', [2])


def test_real_wheel_allocator_admits_host_backed_length_above_gpu_capacity():
    """Real CPU BlockPool/KVCacheManager: X=4, Y=6, two usable GPU pages."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, MLAAttentionSpec
    from vllm.v1.request import RequestStatus
    from vllm_hcu.patch.platform.framework_opt.patch_hisparse_gpu_block_reclaim import bind_capacity_admission
    spec = MLAAttentionSpec(block_size=2, num_kv_heads=1, head_size=3,
                            dtype=torch.uint8, cache_dtype_str='fp8_ds_mla')
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[],
                          kv_cache_groups=[KVCacheGroupSpec(['layer0'], spec)])
    km = KVCacheManager(config, max_model_len=6, scheduler_block_size=2,
                        hash_block_size=2, enable_caching=False)
    request = NS(request_id='long', num_tokens=6, num_computed_tokens=0,
                 num_prompt_tokens=6, num_in_flight_tokens=0, status=RequestStatus.WAITING)
    assert km.allocate_slots(request, 2, full_sequence_must_fit=True) is None
    c = HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=3)
    r = GpuBlockReclaimer(c, km.block_pool)
    r.bind_manager(km, group_indices=(0,), publish=lambda *a: None, quiescent=lambda: True)
    scheduler = NS(kv_cache_manager=km, max_model_len=6)
    connector = NS(gpu_block_reclaimer=r)
    assert bind_capacity_admission(scheduler, connector)
    assert not bind_capacity_admission(scheduler, connector)
    assert km.allocate_slots(request, 2, full_sequence_must_fit=True) is not None
    assert km.block_pool.get_num_free_blocks() == 1
    assert r.host_reservations == {'long': 3}
    # A second request cannot consume the first request's future host backing.
    other = NS(**vars(request)); other.request_id = 'other'
    assert km.allocate_slots(other, 2, full_sequence_must_fit=True) is None
    # Host allocation by another caller observes the same reservation.
    with pytest.raises(RuntimeError, match='host slots are reserved'):
        c.register_request('other', 1)
    # Actual GPU tail allocation remains bounded: no fabricated free blocks.
    request.num_computed_tokens = 4
    assert km.allocate_slots(request, 2) is None


def test_platform_constructor_installs_scheduler_worker_runtime(monkeypatch):
    import sys
    from types import ModuleType
    from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler
    from vllm_hcu.hisparse.integration.reclaim_runtime import SynchronousReclaimRuntime
    from vllm_hcu.patch.platform.framework_opt import patch_hisparse_gpu_block_reclaim as patch
    s = setup(pages=3)
    base, _, _ = scheduler_fixture(s)
    connector = HiSparseConnector.__new__(HiSparseConnector)
    connector.connector_scheduler = HiSparseConnectorScheduler(async_speculative=False)
    connector.connector_scheduler.bind_coordinator(s.c)
    connector.bind_gpu_block_pool(s.pool)
    def allocate(request, num_new_tokens, full_sequence_must_fit=False):
        return NS()
    s.km.allocate_slots = allocate
    cfg = NS(model_config=NS(enforce_eager=True), cache_config=NS(enable_prefix_caching=False),
             scheduler_config=NS(async_scheduling=False), parallel_config=NS(),
             use_v2_model_runner=False, kv_transfer_config=NS(kv_connector='HiSparseConnector',
             kv_connector_extra_config={'host_pool_gib': 1, 'resident_working_set_tokens': 2,
                                       'reclaim_runtime_factory': 'hcu_reclaim_test_factory.factory'}))
    class Scheduler:
        def __init__(self):
            vars(self).update(vars(base))
            self.vllm_config = cfg
            self.connector = connector
            self.max_model_len = 6
    factory_module = ModuleType('hcu_reclaim_test_factory')
    factory_module.factory = lambda scheduler, conn: SynchronousReclaimRuntime(
        scheduler, conn, workers=s.workers, group_indices=(0,))
    monkeypatch.setitem(sys.modules, factory_module.__name__, factory_module)
    monkeypatch.setenv('VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM', '1')
    monkeypatch.setenv('VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK', '0')
    module = ModuleType(patch.TARGET_MODULE); module.Scheduler = Scheduler
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    scheduler = Scheduler()
    runtime = scheduler._hcu_hisparse_reclaim_runtime
    assert connector.gpu_block_reclaimer.bound
    assert s.km._hcu_hisparse_capacity_binding is connector
    assert runtime.prepare({'r': [4]})
    assert scheduler.schedule().num_scheduled_tokens == {'r': 1}
    assert s.workers[0].reclaim_block_tables['r'][0] == (0,)
