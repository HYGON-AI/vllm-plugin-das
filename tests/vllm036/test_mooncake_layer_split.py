"""CPU-only owner discovery, native byte transfer and completion regressions."""
import asyncio
import copy
import ctypes
import gc
import hashlib
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
import queue
import threading
from collections import OrderedDict, deque
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch
import msgspec
import zmq
import zmq.asyncio
from fastapi import HTTPException

from hcu_vllm_das import mooncake_layer_split as m
from hcu_vllm_das import dsa_cache_layout as placement
from hcu_vllm_das.dsa_cache_layer_split import validate_layer_split_transfer
from test_dsa_cache_layout import config, groups
from dsa_cache_fixtures import cache_group, ring_layer, swa_layer
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import utils
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.v1.engine.core import EngineCore


def hybrid_groups():
    result = groups()
    for name, spec in (
        ('model.layers.0.attn.swa_cache', swa_layer(
            block_size=64, num_kv_heads=1, head_size=32, dtype=torch.uint8, sliding_window=64)),
        ('model.layers.2.attn.compressor', ring_layer(
            block_size=8, num_kv_heads=1, head_size=12, head_size_v=0, dtype=torch.float32)),
    ):
        result.append(cache_group([name], spec))
    result[1].kv_cache_specs['model.layers.7.attn.swa_cache'] = next(iter(result[1].kv_cache_specs.values()))
    return result


def allocated(rank, split):
    cfg, gs = config(), hybrid_groups()
    with patch.object(cfg, 'additional_config', {'hcu_layer_split': {'enabled': split}}, create=True):
        plan = (placement._materialize(cfg, gs, 7, rank) if split else
                DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, gs, 7))
    with patch.object(utils.current_platform, 'is_rocm', return_value=False):
        caches = utils.allocate_kv_cache(plan, torch.device('cpu'), KVCacheLayout.BLHNC)
    return plan, caches


def bare_worker():
    worker = m.OwnerWorker.__new__(m.OwnerWorker)
    worker._draft_context = False
    worker._kv_lease_duration = None
    worker._heartbeat_decoder = msgspec.msgpack.Decoder(m.core.MooncakeLeaseHeartbeat)
    worker._layerwise = False
    worker.projects_draft_context_kv = False
    worker._expired_transfer_ids = {}
    worker.transfer_topo = NS(local_replicates_kv_cache=True)
    worker._draft_groups = {}
    worker._owner_bootstrap = None
    worker._seeded_registration = None
    worker._early_seeded_releases = {}
    worker._waiting_for_publication = set()
    worker._reserved_pull_count = 0
    worker._write_slots = asyncio.Semaphore(10)
    worker._grants = m.fence.Grants()
    worker.engine_id = 'p'
    worker.is_kv_consumer = False
    worker._grant_recoveries = set()
    worker._registration = m.fence.Registration()
    worker._grant_state = m._GrantState.ACTIVE
    worker._layout_by_peer = OrderedDict()
    worker._prepared_transfer_regions = {}
    worker.finished_recving_reqs = set()
    worker.finished_sending_reqs = set()
    worker._failed_recv_reqs = queue.Queue()
    worker._invalid_block_ids = queue.Queue()
    worker._is_hma_required = True
    worker.xfer_stats = m.core.MooncakeKVConnectorStats()
    worker.tp_size = worker.pp_size = 1
    worker.tp_rank = 0
    worker.use_mla = True
    worker._owner_pcp_rank = 0
    worker._physical_blocks_per_logical_kv_block = 1
    return worker


def bare_scheduler():
    scheduler = m.OwnerScheduler.__new__(m.OwnerScheduler)
    scheduler._lease_reqs = {}
    scheduler._kv_lease_duration = None
    scheduler._mamba_checkpoint_backoff = False
    scheduler.vllm_config = NS(num_reprefillable_tokens=0, num_hash_lookahead_tokens=0)
    scheduler.kv_cache_config = NS(hash_block_size=1)
    scheduler._has_mamba = scheduler._bounded_replay = scheduler._has_compressor_state = False
    scheduler._draft_context = False
    scheduler._draft_groups = {}
    return scheduler


def run_prefill_callback(connector, scheduler_output, model_state, execute_state):
    from hcu_vllm_das.dsa_prefill_runner import layer_split_prefill_runner_cls

    class CpuRunner:
        kv_cache_config = None

        def execute_model(self, output, intermediate_tensors):
            self.execute_model_state = execute_state
            return torch.square(intermediate_tensors)

    runner = layer_split_prefill_runner_cls(CpuRunner)()
    runner.kv_connector = NS(kv_connector=connector)
    runner.model_state = model_state
    assert torch.equal(runner.execute_model(scheduler_output, torch.tensor([1, 2])),
                       torch.tensor([1, 4]))


@pytest.mark.parametrize(('role', 'width', 'split'), [('kv_producer', 4, True), ('kv_consumer', 1, False)])
def test_pd_without_l3_runs_the_prefill_callback(role, width, split, monkeypatch):
    cfg = config(width)
    cfg.model_config.use_mla = True
    cfg.additional_config = {'hcu_layer_split': {'enabled': split}}
    cfg.kv_transfer_config = KVTransferConfig(kv_connector=m.CONNECTOR,
        kv_connector_module_path=m.MODULE, kv_role=role)
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, hybrid_groups(), 7)

    def start_native_worker(worker, config, engine_id, cache_config):
        worker.is_kv_producer = config.kv_transfer_config.is_kv_producer
        worker._physical_blocks_per_logical_kv_block = 1

    monkeypatch.setattr(m.core.MooncakeConnectorWorker, '__init__', start_native_worker)
    monkeypatch.setattr(m.core, 'get_mooncake_bootstrap_addr', lambda _: ('127.0.0.1', 18998))
    monkeypatch.setattr(m, 'get_pcp_group', lambda: NS(rank_in_group=1))
    connector = m.HcuLayerSplitMooncakeConnector(cfg, m.KVConnectorRole.WORKER, plan)

    assert connector.supports_transfer_polling
    # Compressor rings have their own replay semantics and are not Mamba state.
    assert not connector.supports_divergent_local_hybrid_hits
    run_prefill_callback(connector, NS(), NS(decoder_replay_layers=None), NS(attn_metadata={}))
    assert connector.connector_worker._l3_store is None


@pytest.mark.parametrize('role', ['kv_producer', 'kv_consumer'])
def test_owner_scheduler_uses_core_mamba_hit_policy(role):
    cfg = config(1)
    cfg.model_config.use_mla = True
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector=m.CONNECTOR, kv_connector_module_path=m.MODULE, kv_role=role)
    plan = NS(transfer_groups=[NS(manager_cls=m.core.MambaManager)])
    with patch.object(m, 'OwnerScheduler') as scheduler:
        connector = m.HcuLayerSplitMooncakeConnector(cfg, m.KVConnectorRole.SCHEDULER, plan)
    scheduler.assert_called_once_with(cfg, cfg.kv_transfer_config.engine_id, plan)
    assert connector.supports_transfer_polling
    assert connector.supports_divergent_local_hybrid_hits is (role == 'kv_consumer')


@pytest.mark.parametrize('mode', ['layerwise', 'unknown'])
def test_owner_connector_rejects_unsupported_transfer_mode_before_worker_start(mode):
    cfg = config(4)
    cfg.model_config.use_mla = True
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector=m.CONNECTOR, kv_connector_module_path=m.MODULE, kv_role='kv_producer',
        kv_connector_extra_config={'transfer_mode': mode})
    with patch.object(m, 'OwnerWorker') as worker, pytest.raises(ValueError, match='transfer_mode'):
        m.HcuLayerSplitMooncakeConnector(cfg, m.KVConnectorRole.WORKER, NS())
    worker.assert_not_called()


@pytest.mark.parametrize(('producer', 'transfer_id', 'blocks', 'early'), [
    (True, 'transfer', [[1]], True),
    (True, 'transfer', [], False),
    (True, 'xfer-seeded-test', [], True),
    (False, 'transfer', [], False),
])
def test_producer_tables_submitted_before_forward(producer, transfer_id, blocks, early):
    connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
    submissions = []
    connector.connector_worker = NS(is_kv_producer=producer, start_load_kv=submissions.append)
    metadata = m.core.MooncakeConnectorMetadata()
    if producer:
        metadata.reqs_to_send['p'] = (transfer_id, blocks)

    connector.bind_connector_metadata(metadata)
    assert submissions == ([metadata] if early else [])
    connector.start_load_kv(None)
    assert submissions == [metadata]
    connector.clear_connector_metadata()
    assert connector._connector_metadata is None
    assert connector._early_transfer_metadata is None


@pytest.mark.parametrize(('producer', 'blocks', 'should_fence'), [
    (True, [[1]], True),
    (True, [], False),
    (False, [], False),
])
def test_finished_owner_stores_are_fenced_before_publication(producer, blocks, should_fence):
    worker = bare_worker()
    worker.is_kv_producer = producer
    worker._owner_pcp_rank = 3
    metadata = m.core.MooncakeConnectorMetadata()
    if producer:
        metadata.reqs_to_send['p'] = ('transfer', blocks)
    calls = []
    event = NS(record=lambda: calls.append('record'), synchronize=lambda: calls.append('wait'))
    with patch.object(m.torch.cuda, 'Event', return_value=event), patch.object(
            m.core.MooncakeConnectorWorker, 'start_load_kv', side_effect=lambda _: calls.append('publish')):
        worker.start_load_kv(metadata)
    assert calls == (['record', 'wait', 'publish'] if should_fence else ['publish'])


@pytest.mark.parametrize('first_token', [False, True])
def test_async_handoff_can_publish_while_next_forward_is_in_flight(monkeypatch, first_token):
    from hcu_vllm_das.dsa_cache_scheduler import AsyncScheduler, IndependentAsyncScheduler

    monkeypatch.delenv('VLLM_HCU_MOONCAKE_FIRST_TOKEN', raising=False)

    async def wait_until(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(0.001)

    async def run():
        context = zmq.asyncio.Context()
        publisher = m.PrefillHandoffPublisher(3)
        owner_scheduler = first_token_scheduler(producer=True)
        owner_scheduler._handoff_publisher = publisher
        owner_scheduler._handoff_step = owner_scheduler._handoff_retired_step = 0
        owner_scheduler._handoff_ready_steps = {}
        owner_scheduler.get_sw_clipped_blocks = lambda ids: list(ids)
        scheduler = IndependentAsyncScheduler.__new__(IndependentAsyncScheduler)
        scheduler.connector = NS(connector_scheduler=owner_scheduler)

        def request(transfer_id, status=m.core.RequestStatus.RUNNING, stale=0, inflight=1):
            params = {'transfer_id': transfer_id, 'do_remote_decode': True}
            if first_token:
                params[m.FIRST_TOKEN_KEY] = {'version': m.FIRST_TOKEN_VERSION}
            else:
                params['_p_side_truncated'] = True
            return NS(request_id=transfer_id, status=status, num_stale_output_tokens=stale,
                      num_in_flight_tokens=inflight, kv_transfer_params=params,
                      num_prompt_tokens=65, num_computed_tokens=65, output_token_ids=[19])

        requests = [request('finished'), request('aborted'), request('stale', stale=1),
                    request('next_write', inflight=2)]
        scheduler.requests = {req.request_id: req for req in requests}
        model_outputs = [Future(), Future()]
        model_outputs[0].set_result(object())

        def update(_, step, output):
            assert output is model_outputs[0].result()
            assert engine.batch_queue[0][1] is second
            assert not model_outputs[1].done()
            completed = (m.core.RequestStatus.FINISHED_LENGTH_CAPPED if first_token
                         else m.core.RequestStatus.FINISHED_STOPPED)
            for req in requests:
                req.status = (m.core.RequestStatus.FINISHED_ABORTED if req.request_id == 'aborted'
                              else completed)
                delayed, response = owner_scheduler.request_finished(req, ([5],))
                if first_token and req.request_id == 'finished':
                    assert delayed and response[m.FIRST_TOKEN_KEY]['prompt_tokens'] == 65
                    assert '_p_side_truncated' not in req.kv_transfer_params
            return {}

        monkeypatch.setattr(AsyncScheduler, 'update_from_output', update)
        first = NS(total_num_scheduled_tokens=4, pending_structured_output_tokens=False,
                   num_scheduled_tokens=dict.fromkeys(scheduler.requests, 1))
        second = NS(total_num_scheduled_tokens=1, pending_structured_output_tokens=False)
        first.has_structured_output_spec_decode = second.has_structured_output_spec_decode = False
        first.kv_checksums_to_send = second.kv_checksums_to_send = {}
        first.kv_connector_metadata = owner_scheduler.build_connector_meta(first)
        second.kv_connector_metadata = owner_scheduler.build_connector_meta(second)
        batch_outputs = iter((first, second))
        scheduler.has_requests = lambda: True
        scheduler.schedule = lambda _: next(batch_outputs)
        scheduler.get_grammar_bitmask = lambda _: None
        sample_results = iter(model_outputs)
        engine = EngineCore.__new__(EngineCore)
        engine.deferred_step = None
        engine.num_executed_steps = 0
        engine._pp_admission = False
        engine.collect_stats = False
        engine.vllm_config = NS(observability_config=NS(enable_logging_iteration_details=False))
        scheduler.should_schedule = lambda: True
        engine.scheduler = scheduler
        engine.batch_queue = deque()
        engine.batch_queue_size = 2
        engine.is_mm_encoder_only = engine.is_pooling_model = False
        engine._should_throttle_prefills = lambda: False
        engine.model_executor = NS(execute_model=lambda *args, **kwargs: Future(),
                                   sample_tokens=lambda *args, **kwargs: next(sample_results))
        engine.log_error_detail = engine.capture_iteration_details = lambda _: nullcontext()
        engine._process_aborts_queue = lambda: None
        engine._attach_iteration_details = lambda *_: None
        engine._attach_weight_version = lambda *_: None

        workers = [bare_worker() for _ in publisher.endpoints]
        completions = [asyncio.Event() for _ in workers]
        fences = [asyncio.Event() for _ in workers]
        for rank, worker in enumerate(workers):
            worker.sender_loop = asyncio.get_running_loop()
            worker.async_zmq_ctx = context
            worker.is_kv_producer = True
            worker._owner_pcp_rank = rank
            worker.reqs_need_send = {}
            worker._prefill_handoff = None
            worker._l3_store = None
            worker.is_kv_consumer = False
            # Owner 2 misses the fast message. It must still receive the table
            # and must only publish once via the normal scheduler metadata.
            endpoints = (*publisher.endpoints[:2], publisher.endpoints[2] + '-unused')
            worker.bind_prefill_handoff(endpoints)

            publish = worker._publish_prefill_handoff

            async def published(message, registration, publish=publish, done=completions[rank]):
                await publish(message, registration)
                done.set()

            worker._prefill_handoff._publish = published
        try:
            await wait_until(lambda: all(s.poll(0, zmq.POLLOUT) for s in publisher._sockets[:2]))
            assert engine.step_with_batch_queue() == (None, True)
            assert engine.step_with_batch_queue() == ({}, True)
            assert second.kv_connector_metadata.reqs_to_send == {}
            await wait_until(lambda: all(1 in w._prefill_handoff._submitted for w in workers[:2]))
            assert all(not done.is_set() for done in completions)
            assert all(not worker.reqs_need_send for worker in workers)

            # On rank 1 the draft stores are still in-flight even when rank 0
            # is ready and the worker FIFO already has the next forward.
            for rank in (0, 1):
                connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
                connector.connector_worker = workers[rank]
                connector.bind_connector_metadata(first.kv_connector_metadata)
                queried = asyncio.Event()

                def is_written(fence=fences[rank], queried=queried):
                    queried.set()
                    return fence.is_set()

                with patch.object(m.torch.cuda, 'Event', return_value=NS(
                        record=lambda: None, query=is_written)):
                    connector.wait_for_save()
                await wait_until(queried.is_set)
                assert not completions[rank].is_set()
                fences[rank].set()
                await wait_until(completions[rank].is_set)
                send = workers[rank].reqs_need_send.pop('finished')
                assert send.ready.is_set() and send.local_block_ids == [[5]]
                assert not workers[rank].reqs_need_send
                assert not model_outputs[1].done()

            # Verify the real FIFO fallback maps only the eligible request to
            # the old batch. The two unqualified completions remain queued.
            later = owner_scheduler.build_connector_meta(NS(total_num_scheduled_tokens=0, kv_checksums_to_send={}))
            assert later.hcu_pd_ready_steps == {'finished': 1}
            assert later.reqs_not_processed == {'aborted'}
            assert set(later.reqs_to_send) == {'finished', 'stale', 'next_write'}
            # Ignore unrelated legacy transfers while exercising exactly-once
            # delivery of the finished request on all three owners.
            later.reqs_to_send = {'finished': later.reqs_to_send['finished']}
            later.reqs_not_processed = set()
            with patch.object(m.torch.cuda, 'Event', return_value=NS(
                    record=lambda: None, query=lambda: True)):
                for worker in workers:
                    worker.start_load_kv(later)
            await wait_until(completions[2].is_set)
            assert not workers[0].reqs_need_send and not workers[1].reqs_need_send
            assert workers[2].reqs_need_send['finished'].ready.is_set()
        finally:
            for worker in workers:
                await worker._prefill_handoff.close()
                worker._prefill_handoff = None
                del worker.async_zmq_ctx
            publisher.close()
            context.term()

    asyncio.run(run())


@pytest.mark.parametrize(('load', 'save', 'publish_pd'), [
    (True, False, False),
    (False, True, False),
    (True, True, False),
    (True, True, True),
])
def test_l3_jobs_are_submitted_once_before_forward(load, save, publish_pd):
    worker = bare_worker()
    worker.is_kv_producer = True
    calls = []
    ready = NS(record=lambda: calls.append('record L3'))
    written = NS(record=lambda: calls.append('record P/D'),
                 synchronize=lambda: calls.append('wait P/D'))
    worker._l3_store = NS(submit=lambda loads, saves, event: calls.append((loads, saves, event)),
                          close=lambda: None)
    connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
    connector.connector_worker = worker
    metadata = m.core.MooncakeConnectorMetadata()
    if publish_pd:
        metadata.reqs_to_send['finished'] = ('transfer', [[1]])
    metadata.hcu_l3_loads = {'hit': object()} if load else {}
    metadata.hcu_l3_saves = {'finished': object()} if save else {}
    expected = ['record L3', (metadata.hcu_l3_loads, metadata.hcu_l3_saves, ready)]
    if publish_pd:
        expected += ['record P/D', 'wait P/D']
    expected.append('publish')

    with patch.object(m.torch.cuda, 'Event', side_effect=[ready, written]), patch.object(
            m.core.MooncakeConnectorWorker, 'start_load_kv', side_effect=lambda _: calls.append('publish')):
        connector.bind_connector_metadata(metadata)
        assert calls == expected
        connector.start_load_kv(None)
    assert calls == expected


@pytest.mark.parametrize(('status', 'read_succeeded'), [
    (m.core.RequestStatus.FINISHED_ABORTED, True),
    (m.core.RequestStatus.FINISHED_ERROR, False),
])
def test_finished_request_retains_blocks_while_l3_read_is_running(status, read_succeeded):
    scheduler = bare_scheduler()
    scheduler._has_compressor_state = False
    scheduler._l3_store = m.SchedulerStore(None, 64, None)
    request = NS(request_id='req', kv_transfer_params=None, status=status)
    scheduler._l3_store.pending_loads['req'] = 64

    worker = m.WorkerStore(NS(close=lambda: None), None, None)
    read = Future()
    assert read.set_running_or_notify_cancel()
    worker.loads['req'] = read

    def poll():
        return worker.collect(NS(finished_sending=set(), finished_recving=set(),
                                 failed_recving=set()))

    try:
        assert scheduler.request_finished(request, ([1],)) == (True, None)
        assert 'req' in scheduler._l3_store.pending_loads
        assert not poll().finished_recving
        assert not scheduler._l3_store.saves

        read.set_result(read_succeeded)
        results = poll()
        assert results.finished_recving == {'req'}
        assert results.failed_recving == (set() if read_succeeded else {'req'})
        scheduler._l3_store.update_load_results(results)
        assert not scheduler._l3_store.pending_loads
        assert not scheduler._l3_store.failed
    finally:
        worker.close()


def registrations(split=True):
    plan, caches = allocated(0, split)
    _, manifest = m.describe_caches(plan, caches)
    return [m.OwnerRegistration(protocol=m.PROTOCOL, engine_id='p',
        pcp_rank=rank, pcp_size=8, split=split, source_ids=[2, 8, 14, 20],
        addr=f'tcp://127.0.0.1:{19000 + rank}', manifest=manifest,
        sends=[name for name in manifest if m.transfer_owner(name, (2, 8, 14, 20), 8, split) == rank]
    ) for rank in range(8)]


@pytest.mark.parametrize('split', [False, True])
def test_bootstrap_waits_for_all_eight_and_covers_every_layer_once(split):
    async def run():
        server = m.OwnerBootstrap('127.0.0.1', 0)
        regs = registrations(split)
        for payload in regs[:-1]:
            await server.register_worker(payload)
        with pytest.raises(HTTPException) as exc:
            await server.query()
        assert exc.value.status_code == 503
        await server.register_worker(regs[-1])
        await server.register_worker(regs[-1])  # idempotent retry
        engine, peers = m.validate_peers(await server.query_owners(), regs[0].manifest)
        assert engine == 'p' and len(peers) == 8
        assert all(not regs[rank].sends for rank in range(4, 7))
        assert regs[7].sends == (['model.layers.7.attn.swa_cache'] if split else [])
        assert sum(len(p.sends) for p in regs) == len(regs[0].manifest)
    asyncio.run(run())


@pytest.mark.parametrize('fault', ['rank', 'owner', 'schema', 'addr', 'engine'])
def test_bootstrap_rejects_conflicting_registration(fault):
    async def run():
        server = m.OwnerBootstrap('127.0.0.1', 0)
        regs = registrations()
        await server.register_worker(regs[0])
        payload = regs[1].model_copy(deep=True)
        if fault == 'rank': payload.pcp_rank = 8
        elif fault == 'owner': payload.sends = regs[0].sends
        elif fault == 'schema': payload.manifest[next(iter(payload.manifest))]['bytes'] += 1
        elif fault == 'addr': payload.addr = regs[0].addr
        else: payload.engine_id = 'wrong'
        with pytest.raises(HTTPException):
            await server.register_worker(payload)
    asyncio.run(run())


@pytest.mark.parametrize('split', [False, True])
def test_native_transfer_descriptors_copy_only_owned_live_pages(split):
    async def run():
        dst_plan, dst = allocated(0, False)
        dst_regions, dst_manifest = m.describe_caches(dst_plan, dst)
        # Reserve disjoint physical block IDs for the three native groups.
        src_blocks, dst_blocks = [[1, 3], [2], [4]], [[2, 5], [3], [6]]
        expected = {}
        for cache in dst.values():
            cache.untyped_storage().fill_(173)
        before = bytes(dst[next(iter(dst))].untyped_storage())
        touched = set()
        for rank in range(8):
            plan, caches = allocated(rank, split)
            regions, manifest = m.describe_caches(plan, caches)
            assert manifest == dst_manifest
            worker = bare_worker()
            worker.kv_cache_config = plan
            worker._manifest = manifest
            worker._regions = [r for r in regions if m.transfer_owner(r.layer_name, (2, 8, 14, 20), 8, split) == rank]
            worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])
            for idx, region in enumerate(worker._regions):
                for block in src_blocks[region.group_index]:
                    caches[region.layer_name][block].fill_(11 + rank * 7 + idx)
                    expected[region.layer_name, block] = caches[region.layer_name][block].clone()
            meta = m.core.MooncakeXferMetadata(remote_hostname='localhost', remote_port=1,
                remote_tp_size=1, remote_tp_rank=0, req_blocks={'d': ('x', dst_blocks)},
                kv_caches_base_addr=[r.base_addr for r in dst_regions],
                block_lens=[r.block_len for r in dst_regions], kv_block_lens=[r.kv_block_len for r in dst_regions],
                registered_layer_names=[r.layer_name for r in dst_regions],
                registered_layer_indices=[r.layer_index for r in dst_regions],
                registered_group_indices=[r.group_index for r in dst_regions],
                registered_shared_group_ids=[[] for _ in dst_regions],
                registered_row_offsets=[-1 for _ in dst_regions], layout_id=1)
            local, remote, error = worker._prepare_transfer_regions(meta)
            assert error is None
            assert worker._lookup_peer_layout(meta) == (local, remote)
            send = m.OwnerSendBlockMeta('p', 'x', src_blocks, asyncio.Event())
            worker.reqs_need_send = {'x': send}
            srcs, dsts, sizes, errors, error = await worker._build_transfer_params([('d', send)], meta, local, remote)
            assert not errors and error is None
            base = dst[next(iter(dst))].untyped_storage().data_ptr()
            for src, target, size in zip(srcs, dsts, sizes):
                span = set(range(target - base, target - base + size))
                assert not span & touched  # each page has exactly one writer
                touched.update(span)
                ctypes.memmove(target, src, size)
        for region in dst_regions:
            for src_block, dst_block in zip(src_blocks[region.group_index], dst_blocks[region.group_index]):
                assert torch.equal(dst[region.layer_name][dst_block], expected[region.layer_name, src_block])
        after = bytes(dst[next(iter(dst))].untyped_storage())
        assert all(a == b for i, (a, b) in enumerate(zip(before, after)) if i not in touched)
        assert not torch.cuda.is_initialized()
    asyncio.run(run())


@pytest.mark.parametrize('failure', [False, True])
def test_completion_waits_for_every_owner_even_after_failure(failure):
    worker = bare_worker()
    pull = m.core.PullReqMeta('d', 'x', [[2], [3]], 'p', 'http://localhost', pull_tasks_count=8)
    response = m.core.MooncakeXferResponse(m.core.MooncakeXferResponseStatus.FINISH, ok_reqs=['d'])
    peers = [{'d': pull} for _ in range(8)]
    for i in range(7):
        if failure and i == 2:
            worker._handle_failed_recv(peers[i], ['d'], 'injected owner failure')
        else:
            worker.process_pulling_result(response, peers[i])
            worker.process_pulling_result(response, peers[i])  # duplicate ACK cannot decrement again
        assert not worker.finished_recving_reqs
    worker.process_pulling_result(response, peers[-1])
    assert worker.finished_recving_reqs == {'d'} and pull.pull_tasks_count == 0
    assert pull.failed == failure
    assert worker._failed_recv_reqs.qsize() == int(failure)


def test_consumer_rejects_missing_peer_or_schema_before_any_write():
    regs = registrations()
    data = dict(protocol=m.PROTOCOL, workers=[p.model_dump() for p in regs])
    with pytest.raises(ValueError, match='Incomplete'):
        m.validate_peers(dict(data, workers=data['workers'][:-1]), regs[0].manifest)
    wrong = copy.deepcopy(regs[0].manifest)
    wrong['model.layers.2.attn.compressor']['block_size'] = 16
    with pytest.raises(ValueError, match='schemas differ'):
        m.validate_peers(data, wrong)


@pytest.mark.parametrize('blocks,error', [
    ([[1]], 'group count'),
    ([[2], [3], [7]], 'exceeds its pool'),
])
def test_consumer_rejects_nonempty_invalid_destination_block_tables(blocks, error):
    worker = bare_worker()
    worker.kv_cache_config, _ = allocated(0, False)
    with pytest.raises(ValueError, match=error):
        worker._validate_destination_ids(blocks)


def test_guard_requires_explicit_plugin_connector_and_producer():
    cfg = config()
    for transfer in (object(), NS(kv_connector='MooncakeConnector'),
                     NS(kv_connector=m.CONNECTOR, kv_connector_module_path=m.MODULE, kv_role='kv_consumer')):
        cfg.kv_transfer_config = transfer
        with pytest.raises(ValueError, match='owner-aware'):
            validate_layer_split_transfer(cfg)
    cfg.kv_transfer_config = NS(kv_connector=m.CONNECTOR, kv_connector_module_path=m.MODULE, kv_role='kv_producer')
    validate_layer_split_transfer(cfg)


def test_public_connector_factory_resolves_hma_plugin():
    transfer = KVTransferConfig(kv_connector=m.CONNECTOR,
        kv_connector_module_path=m.MODULE, kv_role='kv_producer')
    assert KVConnectorFactory.get_connector_class(transfer) is m.HcuLayerSplitMooncakeConnector
    assert KVConnectorFactory.supports_hma_config(transfer)


def test_l3_layout_includes_bounded_replay_swa_and_excludes_compressor_state():
    from dataclasses import replace

    cfg, gs = config(), hybrid_groups()
    gs[1] = replace(gs[1], manager_config=gs[1].manager_config.replace_params(bounded_replay=True))
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, gs, 7)
    layout = m.PrefixLayout.from_cache_config('weights-v1', plan, (2, 8, 14, 20), 8)

    assert plan.prefix_cacheable_group_ids == (0,)
    assert tuple(layout.block_sizes) == (0, 1)
    main = [component for component in layout.components if component.group_id == 0]
    assert [component.owner_rank for component in main] == [0, 1, 2, 3]
    for component, layer in zip(main, (2, 8, 14, 20)):
        source = f'model.layers.{layer}.attn'
        assert component.layer_names == (source, source + '.indexer.k_cache')
    swa = [component for component in layout.components if component.group_id == 1]
    assert len(swa) == 2
    assert {name for component in swa for name in component.layer_names} == {
        'model.layers.0.attn.swa_cache', 'model.layers.7.attn.swa_cache',
    }
    assert all(component.window_tokens == 63 for component in swa)


@pytest.mark.parametrize('bounded_replay', [False, True])
@pytest.mark.parametrize(('writer_length', 'expected_hit'), [(512, 512), (514, 0)])
def test_l3_only_publishes_written_late_swa_pages(bounded_replay, writer_length, expected_hit):
    from hcu_vllm_das.dsv41.mooncake_l3 import SchedulerStore
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill

    cfg, gs = config(), groups()
    cfg.cache_config.swa_bounded_replay = True
    early = 'model.layers.20.attn.swa_cache'
    late = 'model.layers.21.attn.swa_cache'
    spec = swa_layer(block_size=32, num_kv_heads=1, head_size=32,
                                dtype=torch.uint8, sliding_window=128,
                                bounded_replay=bounded_replay)
    gs.append(cache_group([early, late], spec))
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, gs, 32)
    layout = m.PrefixLayout.from_cache_config('weights-v1', plan, (2, 8, 14, 20), 8)
    store = MemoryStore()
    scheduler = SchedulerStore(layout, 32, store)
    hashes = [bytes([i]) for i in range(1, 17)]
    writer = NS(request_id='writer', block_hashes=hashes,
                num_prompt_tokens=writer_length, num_computed_tokens=writer_length)
    reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                skip_reading_external_kv=False)
    # Allocate all pages, but leave the dropped rows of the late layer unwritten.
    block_ids = (list(range(1, 9)), list(range(1, 18)))
    source = ctypes.create_string_buffer(18 * 32)
    written_start = writer_length - 128
    ctypes.memset(ctypes.addressof(source) + 32 + written_start, 1, 128)
    destination = ctypes.create_string_buffer(18 * 32)

    record_prefill(scheduler, writer.request_id, writer_length)
    assert scheduler.save_finished(writer, block_ids, wait_for_pd=False)
    job = scheduler.saves[writer.request_id].for_replay_mode('full')
    late_pages = [page for page in job.pages if late in page.component.layer_names]
    assert any(page.index == 12 and early in page.component.layer_names for page in job.pages)
    store.objects = {page.key: [] for page in job.pages if page not in late_pages}
    late_rank = next(component.owner_rank for component in layout.components
                     if late in component.layer_names)

    def bind(buffer):
        region = NS(layer_name=late, base_addr=ctypes.addressof(buffer), block_len=32, kv_block_len=32)
        return m.OwnerBuffers(late_rank, [region], {late: 18})

    assert bind(source).save(store, late_pages, block_ids, None)
    assert scheduler.lookup(reader, 0) == (expected_hit, bool(expected_hit))
    if expected_hit:
        scheduler.load_after_alloc(reader, NS(get_block_ids=lambda: block_ids), expected_hit)
        load = scheduler.loads[reader.request_id]
        assert bind(destination).load(store, [page for page in load.pages
                                             if late in page.component.layer_names], load.block_ids)
        assert destination[32 + 384:32 + 512] == bytes([1]) * 128
    else:
        assert not late_pages


def test_l3_draft_does_not_republish_evicted_page_outside_target_replay():
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill

    cfg, gs = config(), groups()
    for layer, is_draft in ((21, False), (40, True)):
        name = f'model.layers.{layer}.attn.swa_cache'
        gs.append(cache_group([name], swa_layer(
            block_size=32, num_kv_heads=1, head_size=32, dtype=torch.uint8,
            sliding_window=128, is_draft=is_draft, bounded_replay=not is_draft,
        )))
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, gs, 32)
    layout = m.PrefixLayout.from_cache_config('weights-v1', plan, (2, 8, 14, 20), 8)
    store = MemoryStore()
    scheduler = m.SchedulerStore(layout, 32, store)
    hashes = [bytes([i]) for i in range(1, 17)]
    block_ids = (list(range(1, 9)), list(range(1, 18)), list(range(1, 18)))

    def save(length):
        writer = NS(request_id=str(length), block_hashes=hashes,
                    num_prompt_tokens=length, num_computed_tokens=length)
        record_prefill(scheduler, writer.request_id, length)
        assert scheduler.save_finished(writer, block_ids, wait_for_pd=False)
        job = scheduler.saves[writer.request_id].for_replay_mode('full')
        store.objects.update({page.key: [] for page in job.pages})
        return job.pages

    initial = save(512)
    reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                skip_reading_external_kv=False)
    assert scheduler.lookup(reader, 0) == (512, True)
    evicted = next(page for page in initial if page.component.replicated and page.index == 12)
    del store.objects[evicted.key]
    assert evicted not in save(520)
    assert scheduler.lookup(reader, 0) == (0, False)


@pytest.mark.parametrize('evicted_group', [1, 2], ids=['late-swa', 'draft'])
def test_l3_replay_windows_cannot_mix_aligned_snapshots(evicted_group):
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill

    cfg, gs = config(), groups()
    for layer, is_draft in ((21, False), (40, True)):
        gs.append(cache_group([f'model.layers.{layer}.attn.swa_cache'], swa_layer(
            block_size=32, num_kv_heads=1, head_size=32, dtype=torch.uint8,
            sliding_window=128, is_draft=is_draft, bounded_replay=not is_draft,
        )))
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, gs, 32)
    layout = m.PrefixLayout.from_cache_config('snapshot', plan, (2, 8, 14, 20), 8)
    store = MemoryStore()
    scheduler = m.SchedulerStore(layout, 32, store)
    hashes = [bytes([i]) for i in range(1, 19)]
    block_ids = (list(range(1, 10)), list(range(1, 19)), list(range(1, 19)))

    def bind(component, buffer):
        (name,) = component.layer_names
        region = NS(layer_name=name, base_addr=ctypes.addressof(buffer), block_len=32, kv_block_len=32)
        return m.OwnerBuffers(component.owner_rank, [region], {name: 19})

    def save(request_id, stop, value, start=0):
        writer = NS(request_id=request_id, block_hashes=hashes,
                    num_prompt_tokens=stop, num_computed_tokens=stop)
        record_prefill(scheduler, request_id, stop, start)
        assert scheduler.save_finished(writer, block_ids, False)
        job = scheduler.saves[request_id].for_replay_mode('full')
        for component in layout.components:
            pages = [page for page in job.pages if page.component == component]
            if component.replay_write_window:
                buffer = ctypes.create_string_buffer(19 * 32)
                ctypes.memset(ctypes.addressof(buffer) + 32 + stop - 128, value, 128)
                assert bind(component, buffer).save(store, pages, block_ids, None)
            else:
                store.objects.update({page.key: [] for page in pages})
        return job.pages

    first = save('first', 512, 1)
    missing = next(page for page in first if page.component.group_id == evicted_group and page.index == 14)
    valid = store.objects.pop(missing.key)
    second = save('second', 576, 2)
    overlap = next(page for page in second if page.component == missing.component and page.index == 14)
    assert missing.key != overlap.key
    assert store.objects[overlap.key] == [bytes([2]) * 32]
    assert {page.key for page in first if not page.component.window_tokens}.issubset(
        page.key for page in second if not page.component.window_tokens)
    assert not any(page.component.replay_write_window
                   for page in save('inherited', 576, 3, start=512))

    reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                skip_reading_external_kv=False)
    assert scheduler.lookup(reader, 0) == (0, False)
    store.objects[missing.key] = valid
    assert scheduler.lookup(reader, 448) == (0, False)
    assert scheduler.lookup(reader, 384) == (128, True)
    assert scheduler.lookup(reader, 0) == (512, True)
    scheduler.load_after_alloc(reader, NS(get_block_ids=lambda: block_ids), 512)
    job = scheduler.loads[reader.request_id]
    for component in (component for component in layout.components if component.replay_write_window):
        pages = [page for page in job.pages if page.component == component]
        assert {page.index for page in pages} == {12, 13, 14, 15}
        buffer = ctypes.create_string_buffer(19 * 32)
        assert bind(component, buffer).load(store, pages, job.block_ids)
        assert buffer[32 + 384:32 + 512] == bytes([1]) * 128


@pytest.mark.parametrize(('model_state', 'execute_state', 'expected_hit'), [
    (NS(decoder_replay_layers=None), NS(attn_metadata={}), 512),
    (NS(), NS(attn_metadata={}), 0),
    (NS(decoder_replay_layers=NS()), NS(attn_metadata={}), 0),
    (NS(decoder_replay_layers=None), NS(attn_metadata=None), 0),
    (NS(decoder_replay_layers=None), None, 0),
], ids=['explicitly-disabled', 'unreported', 'unknown-replay-object', 'no-metadata', 'no-forward'])
def test_l3_publishes_full_window_only_when_forward_mode_is_confirmed(
        model_state, execute_state, expected_hit):
    from hcu_vllm_das.dsv41.mooncake_l3 import PageComponent
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill

    components = [PageComponent(0, 64, 0, ('main',)),
                  PageComponent(1, 32, 0, ('late',), 127,
                                bounded_replay=True, replay_write_window=128)]
    layout = m.PrefixLayout('full-forward', 4, components, {})
    store = MemoryStore()
    store.close = lambda: None

    def save(store, pages, block_ids, replicate_config):
        store.objects.update({page.key: [] for page in pages})
        return True

    scheduler = m.SchedulerStore(layout, 32, store)
    hashes = [bytes([index]) for index in range(16)]
    writer = NS(request_id='writer', block_hashes=hashes, num_prompt_tokens=512,
                num_computed_tokens=512)
    output = record_prefill(scheduler, writer.request_id, 512)
    worker = m.WorkerStore(store, NS(save=save), None)
    connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
    connector.connector_worker = NS(_l3_store=worker)
    try:
        run_prefill_callback(connector, output, model_state, execute_state)
        assert scheduler.save_finished(writer, (list(range(1, 9)), list(range(1, 17))), False)
        worker.submit({}, scheduler.saves, NS(synchronize=lambda: None))
        assert worker.saves[writer.request_id][0].result(timeout=5)
        assert len(store.objects) == (12 if expected_hit else 8)
        reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                    skip_reading_external_kv=False)
        assert scheduler.lookup(reader, 0) == (expected_hit, bool(expected_hit))
        if expected_hit:
            assert {key for key in store.objects if ':window:' in key} == {
                page.key for page in layout.pages(hashes, 32, 0, 512, 'full')
                if page.component.window_tokens
            }
    finally:
        worker.close()


def test_l3_same_boundary_cannot_mix_actual_core_replay_modes(monkeypatch):
    from hcu_vllm_das.dsa_prefill_runner import layer_split_prefill_runner_cls
    from hcu_vllm_das.dsv41.mooncake_l3 import PageComponent
    from test_dsv41_mooncake_l3 import MemoryStore
    from vllm.models.deepseek_v41.nvidia import model_state as native

    store = MemoryStore()
    store.close = lambda: None
    components = [
        PageComponent(0, 64, 0, ('main',)),
        PageComponent(1, 32, 0, ('late',), 127, bounded_replay=True, replay_write_window=128),
        PageComponent(2, 32, 0, ('draft',), 127, replicated=True, replay_write_window=128),
    ]
    layout = m.PrefixLayout('replay-modes', 4, components, {})
    scheduler = m.SchedulerStore(layout, 32, store)
    hashes = [bytes([index]) for index in range(16)]
    block_ids = (list(range(1, 9)), list(range(1, 17)), list(range(1, 17)))

    def buffers():
        data = {name: ctypes.create_string_buffer(17 * 32) for name in ('main', 'late', 'draft')}
        regions = [NS(layer_name=name, base_addr=ctypes.addressof(buf), block_len=32, kv_block_len=32)
                   for name, buf in data.items()]
        return data, m.OwnerBuffers(0, regions, dict.fromkeys(data, 17))

    source, owner = buffers()
    worker = m.WorkerStore(store, owner, None)
    connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
    connector.connector_worker = NS(_l3_store=worker)
    state = native.DeepseekV41ModelState.__new__(native.DeepseekV41ModelState)
    state.decoder_replay_layers = NS(window=128, first_swa_prefix='first', replay_batch=None)
    state.vllm_config = NS(parallel_config=NS(data_parallel_size=1))
    state.replay_cudagraphs = None
    state.pcp_size = 4
    state._keeps_rows_np = np.zeros(2, dtype=bool)
    state._pcp_replay_start = NS(copy_to_gpu=torch.from_numpy)
    state._kept_rows = torch.arange(384)
    state._kept_kv_start = torch.zeros(2)
    state._replay_attn_groups = (None, None)
    state._kept_input_batch = lambda batch, slots, *args: (batch, slots)
    # Keep Core's branch and replay batch construction. Stub only metadata
    # and device work so both real outcomes can be exercised on the CPU.
    monkeypatch.setattr(native.DefaultModelState, 'prepare_attn', lambda *a, **kw: {'first': None})
    monkeypatch.setattr(native, 'create_forward_context', lambda *a, **kw: None)
    monkeypatch.setattr(native, 'build_slot_mappings_by_layer', lambda *a: None)

    class Runner:
        kv_cache_config = None
        kv_connector = NS(kv_connector=connector)
        model_state = state

        def execute_model(self, output, intermediate_tensors):
            lengths = np.array(list(output.num_scheduled_tokens.values()))
            local_lengths = lengths // 4
            batch = NS(
                num_reqs=len(lengths), idx_mapping_np=np.arange(len(lengths)),
                is_prefilling_np=np.ones(len(lengths), dtype=bool),
                query_start_loc_np=np.r_[0, local_lengths.cumsum()],
                seq_lens_cpu_upper_bound=torch.from_numpy(lengths),
                num_tokens_after_padding=int(local_lengths.sum()),
                pcp=NS(global_query_lens_np=lengths, global_seq_lens_cpu_upper_bound_np=lengths,
                       global_num_tokens=int(lengths.sum())), is_padding=None,
            )
            self.model_state._prepare_replay_batch(
                batch, native.CUDAGraphMode.NONE, (), None, [], None,
                torch.zeros(len(lengths), dtype=torch.int64))
            self.execute_model_state = NS(attn_metadata={})

    runner = layer_split_prefill_runner_cls(Runner)()

    def save(request_id, batch_lengths, value, mode, *, report_mode=True):
        writer = NS(request_id=request_id, block_hashes=hashes, num_prompt_tokens=512,
                    num_computed_tokens=512)
        lengths = {request_id: 512, **batch_lengths}
        output = NS(
            finished_req_ids=set(), preempted_req_ids=set(), num_scheduled_tokens=lengths,
            scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
            scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=0, replay_start=0)
                                for rid in lengths],
        )
        scheduler.record_scheduled_forward(output)
        if report_mode:
            runner.execute_model(output)
            assert (state.decoder_replay_layers.replay_batch is not None) == (mode == 'trimmed')
        assert scheduler.save_finished(writer, block_ids, False)
        for name in ('late', 'draft'):
            ctypes.memset(ctypes.addressof(source[name]) + 13 * 32, value, 128)
        job = scheduler.saves.pop(request_id)
        worker.submit({}, {request_id: job}, NS(synchronize=lambda: None))
        assert worker.saves.pop(request_id)[0].result(timeout=5)
        return job.for_replay_mode(mode).pages

    try:
        full = save('solo', {}, 1, 'full')
        missing = next(page for page in full if page.component.group_id == 1 and page.index == 14)
        original = store.objects.pop(missing.key)
        assert all(page.key in store.objects for page in save('unknown', {}, 3, None, report_mode=False))
        assert missing.key not in store.objects
        trimmed = save('co-batched', {'peer': 1024}, 2, 'trimmed')
        assert missing.key not in store.objects
        reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                    skip_reading_external_kv=False)
        assert scheduler.lookup(reader, 0) == (512, True)
        scheduler.load_after_alloc(reader, NS(get_block_ids=lambda: block_ids), 512)
        load = scheduler.loads[reader.request_id]
        assert load.pages == trimmed
        destination, reader_owner = buffers()
        assert reader_owner.load(store, load.pages, block_ids)
        assert all(destination[name][13 * 32:17 * 32] == b'\x02' * 128 for name in ('late', 'draft'))

        # Neither mode is usable if each has lost a different page.
        del store.objects[next(page.key for page in trimmed if page.component.replicated
                               and page.index == 13)]
        assert scheduler.lookup(reader, 0) == (0, False)
        store.objects[missing.key] = original
        assert scheduler.lookup(reader, 0) == (512, True)
        scheduler.load_after_alloc(reader, NS(get_block_ids=lambda: block_ids), 512)
        load = scheduler.loads[reader.request_id]
        assert load.pages == full
        assert reader_owner.load(store, load.pages, block_ids)
        assert all(destination[name][13 * 32:17 * 32] == b'\x01' * 128 for name in ('late', 'draft'))
    finally:
        worker.close()


def test_l3_native_hash_unit_can_cover_multiple_swa_pages():
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill
    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import KVCacheConfig

    cfg, gs = config(), groups()
    cfg.cache_config = CacheConfig(block_size=64, enable_prefix_caching=True)
    cfg.kv_transfer_config = None
    gs.append(cache_group(['model.layers.21.attn.swa_cache'], swa_layer(
        block_size=32, num_kv_heads=1, head_size=32, dtype=torch.uint8,
        sliding_window=128, bounded_replay=True,
    )))
    plan = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=gs)
    _, hash_unit = resolve_kv_cache_block_sizes(plan, cfg)
    assert hash_unit == 64
    layout = m.PrefixLayout.from_cache_config('weights-v1', plan, (2, 8, 14, 20), 8)
    store = MemoryStore()
    scheduler = m.SchedulerStore(layout, hash_unit, store)
    hashes = [bytes([i]) for i in range(1, 9)]
    writer = NS(request_id='writer', block_hashes=hashes,
                num_prompt_tokens=512, num_computed_tokens=512)
    block_ids = (list(range(1, 9)), list(range(1, 17)))
    record_prefill(scheduler, writer.request_id, 512)
    assert scheduler.save_finished(writer, block_ids, wait_for_pd=False)
    saved = scheduler.saves[writer.request_id].for_replay_mode('full').pages
    store.objects = {page.key: [] for page in saved}
    assert len(store.objects) == len(saved)
    reader = NS(request_id='reader', block_hashes=hashes, num_prompt_tokens=513,
                skip_reading_external_kv=False)
    assert scheduler.lookup(reader, 0) == (512, True)
    scheduler.load_after_alloc(reader, NS(get_block_ids=lambda: block_ids), 512)
    assert scheduler.loads[reader.request_id].pages == saved


@pytest.mark.parametrize("options", [{}, {"hcu_sender_wait_slots": 1}, {"hcu_sender_wait_slots": 160}])
def test_pcp_bootstrap_elects_only_rank_zero_without_mutating_config(monkeypatch, options):
    cfg = config()
    cfg.model_config.use_mla = True
    cfg.kv_transfer_config = KVTransferConfig(kv_connector=m.CONNECTOR,
        kv_connector_module_path=m.MODULE, kv_role='kv_producer', kv_connector_extra_config=options.copy())
    plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        cfg, hybrid_groups(), 7)
    started = []
    def base_init(worker, private, engine, plan):
        assert private is not cfg and private.kv_transfer_config is not cfg.kv_transfer_config
        assert private.kv_transfer_config.get_from_extra_config('bootstrap_server_address', None) == '127.0.0.1:18998'
        worker.is_kv_producer = True
        worker._physical_blocks_per_logical_kv_block = 1
    monkeypatch.setattr(m.core.MooncakeConnectorWorker, '__init__', base_init)
    monkeypatch.setattr(m.core, 'get_mooncake_bootstrap_addr', lambda _: ('127.0.0.1', 18998))
    monkeypatch.setattr(m.OwnerBootstrap, 'start', lambda server: started.append(server))
    for rank in range(8):
        monkeypatch.setattr(m, 'get_pcp_group', lambda: NS(rank_in_group=rank))
        worker = m.OwnerWorker(cfg, 'p', plan)
        assert worker.pcp_rank == rank and worker.pcp_size == 8
        assert cfg.kv_transfer_config.kv_connector_extra_config == options
        assert worker._max_deferred_pulls == options.get('hcu_sender_wait_slots', m.MAX_DEFERRED_PULLS)
        worker.shutdown()
    assert len(started) == 1


def test_draft_context_is_not_silently_omitted():
    cfg = config(1)
    cfg.model_config.use_mla = True
    cfg.kv_transfer_config = KVTransferConfig(kv_connector=m.CONNECTOR,
        kv_connector_module_path=m.MODULE, kv_role='kv_consumer')
    cfg.speculative_config = NS(method='dspark', num_speculative_tokens=5)
    with pytest.raises(ValueError, match='requires explicit DSpark context transfer'):
        m.validate_config(cfg)


@pytest.mark.parametrize('length', [1, 2, 127, 128, 129, 4096])
def test_compressor_handoff_stops_before_decoder_recomputed_token(length):
    scheduler = bare_scheduler()
    scheduler._has_compressor_state = True
    scheduler._has_mamba = scheduler._bounded_replay = False
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request
    request = Request("p", list(range(length)), SamplingParams(max_tokens=7), None)
    request.kv_transfer_params = {"do_remote_decode": True}
    remote = Request("d", list(range(length)), SamplingParams(max_tokens=7), None)
    remote.kv_transfer_params = {"do_remote_prefill": True}
    scheduler.on_new_request(request)
    scheduler.on_new_request(request)  # preemption/re-entry must be idempotent
    expected = length - 1 if length > 1 else 1
    assert request.num_prompt_tokens == expected
    assert len(request._all_token_ids) == len(request.prompt_token_ids) == expected
    assert scheduler._get_remote_prefill_token_count(remote) == expected
    if length > 1:
        assert request.max_tokens == 1


@pytest.mark.parametrize('register', ['never', 'before_timeout', 'publish_after_timeout'])
def test_legacy_payload_only_retires_anonymous_waiters(cpu_sender, monkeypatch, register):
    async def run():
        worker = cpu_sender
        responses = []

        async def ack(parts):
            responses.append(msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse))

        tid = 'xfer-legacy-data'
        meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {'d': (tid, [[2]])}, [], [], [])
        pull = asyncio.create_task(worker.send_kv_to_decode(b'peer', NS(send_multipart=ack), meta))
        while tid not in worker.reqs_need_send:
            await asyncio.sleep(0)
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['producer'] = tid, []
        publication = m.core.MooncakeConnectorMetadata()
        publication.reqs_to_send['producer'] = tid, [[1]]
        if register != 'never':
            await worker.record_send_reqs(allocation)
        if register == 'before_timeout':
            await worker.record_send_reqs(publication)
        await pull
        if register == 'publish_after_timeout':
            assert responses[-1].err_reqs == ['d']
            await worker.record_send_reqs(publication)
            await worker.send_kv_to_decode(b'peer', NS(send_multipart=ack), meta)
        if register == 'never':
            assert responses[-1].err_reqs == ['d']
            assert not (worker.get_finished()[0] or set())
        else:
            assert responses[-1].ok_reqs == ['d']
            assert (worker.get_finished()[0] or set()) == {'producer'}
        assert not worker.reqs_need_send

    monkeypatch.setattr(m.core.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0.05)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.fixture
def cpu_sender():
    return make_cpu_sender()


def make_cpu_sender():
    worker = bare_worker()
    worker.transfer_topo = NS(handshake_target_ranks=lambda _: [0], local_replicates_kv_cache=True)
    worker.opaque_packed_storages = set()
    worker._encoder = msgspec.msgpack.Encoder()
    worker.reqs_need_send = {}
    worker.finished_sending_reqs = set()
    worker._prepare_transfer_regions = lambda _: ([], m.PeerRegions([], 1), None)
    worker.kv_cache_config = NS(transfer_groups=[None])
    return worker


def wire_commit(worker, meta):
    raw = worker._encoder.encode(meta)
    ticket = worker._grants.issue(hashlib.sha256(raw).digest(), worker._registration).ticket
    return worker._encoder.encode(m.fence.Command('commit', worker.engine_id, ticket, raw))


def wire_result(data):
    frame = msgspec.msgpack.decode(data, type=m.fence.Reply)
    assert frame.state == 'result'
    return msgspec.msgpack.decode(frame.result, type=m.core.MooncakeXferResponse)


@asynccontextmanager
async def sender_queue(worker):
    worker.sender_worker_queue = messages = asyncio.Queue()
    worker._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
    responses = asyncio.Queue()

    async def reply(parts):
        responses.put_nowait(wire_result(parts[1]))

    def enqueue(requests):
        meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, requests, [], [], [])
        messages.put_nowait((b'peer', wire_commit(worker, meta)))

    sender = asyncio.create_task(worker._sender_worker(NS(send_multipart=reply)))
    try:
        yield NS(enqueue=enqueue, next=responses.get, join=messages.join, sender=sender)
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)


async def record_sender_pages(worker, **requests):
    metadata = m.core.MooncakeConnectorMetadata()
    for tid, blocks in requests.items():
        metadata.reqs_to_send['p-' + tid] = tid, blocks
    await worker.record_send_reqs(metadata)


@pytest.mark.parametrize('batches,ready_per_batch', [(1, 1), (256, 63)])
def test_partial_results_return_deferred_slots(cpu_sender, monkeypatch, batches, ready_per_batch):
    async def run():
        worker = cpu_sender
        waiting = {}
        completed = []
        descriptors = []

        class TrackedList(list):
            pass

        build = worker._build_transfer_params

        async def track(ready, *args, **kwargs):
            src, dst, sizes, errors, reason = await build(ready, *args, **kwargs)
            arrays = [TrackedList(values) for values in (src, dst, sizes)]
            descriptors.extend(weakref.ref(array) for array in arrays)
            return *arrays, errors, reason

        worker._build_transfer_params = track
        async with sender_queue(worker) as io:
            for i in range(batches):
                ready = {f'a-{i}-{j}': TrackedList([[1]]) for j in range(ready_per_batch)}
                tid = f'b-{i}'
                await record_sender_pages(worker, **dict.fromkeys([*ready, tid], []))
                await record_sender_pages(worker, **ready)
                completed.extend(weakref.ref(worker.reqs_need_send[r]) for r in ready)
                completed.extend(weakref.ref(table) for table in ready.values())
                io.enqueue({req: (req, [[2]]) for req in [*ready, tid]})
                assert set((await io.next()).ok_reqs) == set(ready)
                waiting[tid] = [[1]]
            del ready
            gc.collect()
            assert all(ref() is None for ref in completed + descriptors)
            assert len(worker._waiting_for_publication) == batches
            assert set(worker.reqs_need_send) == set(waiting)
            io.enqueue({'C': ('c', [[2]])})
            while 'c' not in worker.reqs_need_send:
                await asyncio.sleep(0)
            assert len(worker._waiting_for_publication) == batches + 1
            await record_sender_pages(worker, c=[[1]])
            assert (await io.next()).ok_reqs == ['C']
            assert len(worker._waiting_for_publication) == batches
            await record_sender_pages(worker, **waiting)
            await io.join()
            done = [(await io.next()).ok_reqs for _ in waiting]
            assert sorted(req for group in done for req in group) == sorted(waiting)
            assert not worker._waiting_for_publication and not worker.reqs_need_send
            assert len((worker.get_finished()[0] or set())) == batches * (ready_per_batch + 1) + 1

    if batches == 1:
        monkeypatch.setattr(m, 'MAX_DEFERRED_PULLS', 2)
    asyncio.run(asyncio.wait_for(run(), timeout=10))


@pytest.mark.parametrize('replace_allocation', [False, True])
def test_expiry_between_reservation_and_core_dispatch(cpu_sender, monkeypatch, replace_allocation):
    async def run():
        worker = cpu_sender
        await record_sender_pages(worker, a=[], b=[])
        await record_sender_pages(worker, a=[[1]])
        worker.reqs_need_send['a'].expire_time = 0

        async def expire():
            worker._expire_sends()
            assert (worker.get_finished()[0] or set()) == {'p-a'}
            if replace_allocation:
                await record_sender_pages(worker, a=[])
                await record_sender_pages(worker, a=[[7]])

        reserve = worker._reserve_payloads
        scanned = []
        def reserve_before_scan(meta):
            outstanding = reserve(meta)
            scanned.append(asyncio.create_task(expire()))
            return outstanding
        monkeypatch.setattr(worker, '_reserve_payloads', reserve_before_scan)

        async with sender_queue(worker) as io:
            io.enqueue({'A': ('a', [[2]]), 'B': ('b', [[2]])})
            failure = await io.next()
            await scanned[0]
            assert failure.err_reqs == ['A'] and failure.status == m.core.MooncakeXferResponseStatus.CONTINUE
            await record_sender_pages(worker, b=[[1]])
            await io.join()
            assert (await io.next()).ok_reqs == ['B']
            assert (worker.get_finished()[0] or set()) == {'p-b'}
            assert set(worker.reqs_need_send) == ({'a'} if replace_allocation else set())
            if replace_allocation:
                assert worker.reqs_need_send['a'].local_block_ids == [[7]]

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_expiry_in_core_wait_reports_failure_while_sibling_is_pending(cpu_sender):
    async def run():
        worker = cpu_sender
        entered = asyncio.Event()

        class Publication(asyncio.Event):
            async def wait(self):
                entered.set()
                return await super().wait()

        await record_sender_pages(worker, a=[], b=[])
        worker.reqs_need_send['a'].ready = Publication()
        async with sender_queue(worker) as io:
            io.enqueue({'A': ('a', [[2]]), 'B': ('b', [[2]])})
            await entered.wait()
            await record_sender_pages(worker, a=[[1]])
            worker.reqs_need_send['a'].expire_time = 0
            worker._expire_sends()
            assert (worker.get_finished()[0] or set()) == {'p-a'}
            failure = await io.next()
            assert failure.status == m.core.MooncakeXferResponseStatus.CONTINUE
            assert failure.err_reqs == ['A'] and len(worker._waiting_for_publication) == 1
            await record_sender_pages(worker, b=[[1]])
            await io.join()
            success = await io.next()
            assert success.ok_reqs == ['B'] and not success.err_reqs
            assert not worker.reqs_need_send and not worker._waiting_for_publication

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize('path', ['queued', 'mixed', 'direct'])
@pytest.mark.parametrize('copy_status', [0, 1])
def test_stopping_sender_drains_active_copy(cpu_sender, path, copy_status):
    async def run():
        worker = cpu_sender
        worker.sender_loop = loop = asyncio.get_running_loop()
        worker._sender_executor = None
        started = asyncio.Event()
        resume = threading.Event()

        def copy_pages(*_):
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(5)
            return copy_status

        async def descriptors(ready, *_, descriptor_spans):
            descriptor_spans['A'] = slice(0, 1)
            assert [req for req, _ in ready] == ['A']
            return [1], [2], [1], [], None

        worker._send_blocks = copy_pages
        worker._build_transfer_params = descriptors
        await record_sender_pages(worker, a=[])
        await record_sender_pages(worker, a=[[1]])
        send = worker.reqs_need_send['a']
        requests = {'A': ('a', [[2]])}
        if path == 'mixed':
            requests['B'] = ('b', [[2]])
        async with sender_queue(worker) as io:
            if path == 'direct':
                meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, requests, [], [], [])
                target = asyncio.create_task(worker.send_kv_to_decode(b'peer', NS(), meta))
            else:
                target = io.sender
                io.enqueue(requests)
            try:
                await started.wait()
                assert send.sending == 1
                target.cancel()
                await asyncio.sleep(0)
                target.cancel()  # Repeated shutdown while the executor is copying.
                joined = asyncio.create_task(io.join())
                await asyncio.sleep(0)
                assert not target.done()
                if path != 'direct':
                    assert not joined.done()
                worker._request_release(send)
                send.expire_time = 0
                worker._expire_sends()
                assert not (worker.get_finished()[0] or set())
            finally:
                resume.set()
            await asyncio.gather(target, return_exceptions=True)
            await joined
            if copy_status and path != 'direct':
                assert send.sending == 1 and not (worker.get_finished()[0] or set())
                with pytest.raises(RuntimeError, match='not drained'):
                    worker._registration.close()
                del worker._registration  # Simulate external transport teardown.
                return
            assert send.sending == 0 and not worker.reqs_need_send
            assert (worker.get_finished()[0] or set()) == {'p-a'}
            assert not (worker.get_finished()[0] or set()) and not worker._waiting_for_publication

    asyncio.run(asyncio.wait_for(run(), timeout=4))


@pytest.mark.parametrize('waiting,mixed', [(19, False), (20, False), (20, True)])
def test_saturated_sender_queue_processes_releases(cpu_sender, monkeypatch, waiting, mixed):
    async def run():
        worker = cpu_sender
        worker.sender_worker_queue = queue_in = asyncio.Queue()
        worker._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        replies = []

        async def reply(parts):
            replies.append((parts[0], wire_result(parts[1])))

        def enqueue(identity, requests):
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, requests, [], [], [])
            queue_in.put_nowait((identity, wire_commit(worker, meta)))

        async def scenario():
            allocation = m.core.MooncakeConnectorMetadata()
            allocation.reqs_to_send['p-ready'] = 'ready', []
            await worker.record_send_reqs(allocation)
            allocation.reqs_to_send['p-ready'] = 'ready', [[1]]
            await worker.record_send_reqs(allocation)
            tids = [f'legacy-{i}' for i in range(waiting)]
            for tid in tids:
                enqueue(b'pull', {tid: (tid, [[2]])})
            while not all(getattr(worker.reqs_need_send.get(tid), 'hcu_pull_pending', False) for tid in tids):
                await asyncio.sleep(0)
            assert not replies
            for tid in tids:
                batch = {tid: (tid, [])}
                if mixed and tid == tids[-1]:
                    batch['ready'] = ('ready', [[2]])
                enqueue(b'release', batch)
            if not mixed:
                enqueue(b'normal', {'ready': ('ready', [[2]])})
            await queue_in.join()
            assert sorted(req for peer, resp in replies if peer == b'pull'
                          for req in resp.err_reqs or []) == sorted(tids)
            assert sorted(req for _, resp in replies for req in resp.ok_reqs or []) == sorted([*tids, 'ready'])
            if mixed:
                assert any(resp.status == m.core.MooncakeXferResponseStatus.CONTINUE for _, resp in replies)
            assert not worker.reqs_need_send and not worker._waiting_for_publication
            assert (worker.get_finished()[0] or set()) == {'p-ready'}

        workers = [asyncio.create_task(worker._sender_worker(NS(send_multipart=reply))) for _ in range(20)]
        try:
            await asyncio.wait_for(scenario(), timeout=3)
        finally:
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 30)
    asyncio.run(run())


@pytest.mark.parametrize("action", ["release", "release_all", "replace", "cancel"])
def test_revalidate_payloads_after_descriptor_build(cpu_sender, monkeypatch, action):
    async def run():
        worker = cpu_sender
        worker.sender_loop = asyncio.get_running_loop()
        worker.kv_cache_config = NS(transfer_groups=[NS(kv_cache_specs={'layer': object()})])
        worker._cache_page_count = lambda name: 64
        worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, 64)

        def region(base):
            return NS(layer_name='layer', group_index=0, base_addr=base,
                      block_len=64, kv_block_len=64)

        regions = [region(1024)], m.PeerRegions([region(2048)], 1)
        await record_sender_pages(worker, a=[], b=[])
        await record_sender_pages(worker, a=[[1, 3]], b=[[4, 5]])
        meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {
            'A': ('a', [[7, 9]]), 'B': ('b', [[10, 11]])}, [], [], [])
        sends = worker._reserve_payloads(meta)
        a, b = sends.values()
        grant = NS(cancelled=False, writers=set())
        batch = m._PullBatch(meta, sends, grant)
        worker._reserved_pull_count = 2
        started, resume = threading.Event(), threading.Event()
        build = m._build_owner_transfer_params_sync

        def pause(*args):
            result = build(*args)
            started.set()
            assert resume.wait(10)
            return result

        monkeypatch.setattr(m, '_build_owner_transfer_params_sync', pause)
        writes = []
        worker._send_blocks = lambda peer, *args: writes.append(args) or 0
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker._sender_executor = pool
            task = asyncio.create_task(worker._write_ready(batch, ['A', 'B'], regions))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                if action == 'cancel':
                    grant.cancelled = True
                elif action == 'replace':
                    worker.reqs_need_send['a'] = m.OwnerSendBlockMeta(
                        'new', 'a', [], asyncio.Event())
                else:
                    releases = {'ra': ('a', [])}
                    if action == 'release_all':
                        releases['rb'] = ('b', [])
                    assert worker._classify_pull(releases, set()) == (list(releases), [], [])
            finally:
                resume.set()
            ok, rejected, _ = await task
        if action in ('cancel', 'release_all'):
            assert not ok and rejected == ['A', 'B'] and not writes
        else:
            assert ok == ['B'] and rejected == ['A']
            assert writes == [([1024 + 4 * 64], [2048 + 10 * 64], [128])]
        assert a.sending == b.sending == 0 and not grant.writers
        for req in ('A', 'B'):
            worker._settle_payload(batch, req)
        assert not worker._reserved_pull_count
        if action in ('release', 'release_all'):
            assert (worker.get_finished()[0] or set()) == {'p-a', 'p-b'}
            assert not (worker.get_finished()[0] or set())
        if action == 'replace':
            assert worker.reqs_need_send['a'].p_req_id == 'new'

    asyncio.run(run())


def test_sender_queue_bound_preserves_ready_sibling_and_recovers(cpu_sender, monkeypatch):
    async def run():
        worker = cpu_sender
        worker.sender_worker_queue = messages = asyncio.Queue()
        worker._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        responses = asyncio.Queue()

        async def reply(parts):
            responses.put_nowait(wire_result(parts[1]))

        def enqueue(requests):
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, requests, [], [], [])
            messages.put_nowait((b'peer', wire_commit(worker, meta)))

        sender = asyncio.create_task(worker._sender_worker(NS(send_multipart=reply)))
        try:
            pub = m.core.MooncakeConnectorMetadata()
            pub.reqs_to_send['published'] = 'ready', []
            await worker.record_send_reqs(pub)
            pub.reqs_to_send['published'] = 'ready', [[1]]
            await worker.record_send_reqs(pub)
            enqueue({'waiting': ('first', [[2]])})
            enqueue({'excess': ('second', [[2]]), 'ready': ('ready', [[2]])})
            assert (await responses.get()).err_reqs == ['excess']
            assert (await responses.get()).ok_reqs == ['ready']
            assert 'second' not in worker.reqs_need_send and len(worker._waiting_for_publication) == 1
            pub.reqs_to_send = {'p-first': ('first', [[1]])}
            await worker.record_send_reqs(pub)
            await messages.join()
            assert (await responses.get()).ok_reqs == ['waiting']
            assert not worker._waiting_for_publication
            enqueue({'retry': ('second', [[2]])})
            while 'second' not in worker.reqs_need_send:
                await asyncio.sleep(0)
            pub.reqs_to_send = {'p-second': ('second', [[1]])}
            await worker.record_send_reqs(pub)
            await messages.join()
            assert (await responses.get()).ok_reqs == ['retry']
            assert (worker.get_finished()[0] or set()) == {'published', 'p-first', 'p-second'}
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    monkeypatch.setattr(m, 'MAX_DEFERRED_PULLS', 1)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_stopping_sender_reaps_deferred_waiters_and_preserves_allocation(cpu_sender):
    async def run():
        worker = cpu_sender
        worker.sender_worker_queue = messages = asyncio.Queue()
        worker._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['producer'] = 'registered', []
        await worker.record_send_reqs(allocation)
        meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {
            'a': ('registered', [[2]]), 'b': ('anonymous', [[2]])}, [], [], [])
        messages.put_nowait((b'peer', wire_commit(worker, meta)))
        initial = asyncio.all_tasks()
        sender = asyncio.create_task(worker._sender_worker(NS()))
        while not worker._waiting_for_publication:
            await asyncio.sleep(0)
        await asyncio.sleep(0)  # Let Core install its publication waiters.
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
        await messages.join()
        assert not worker._waiting_for_publication and not asyncio.all_tasks() - initial
        assert set(worker.reqs_need_send) == {'registered'}
        assert not worker.reqs_need_send['registered'].ready.is_set()
        assert not (worker.get_finished()[0] or set())

    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize('cancel_after_release', [False, True])
def test_release_unblocks_legacy_sender_before_abort_timeout(cpu_sender, monkeypatch, cancel_after_release):
    async def run():
        worker = cpu_sender
        slots = asyncio.Semaphore(2)
        responses = {}

        async def pull(req, tid, blocks):
            async def reply(parts):
                responses[req] = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {req: (tid, blocks)}, [], [], [])
            async with slots:
                await worker.send_kv_to_decode(b'peer', NS(send_multipart=reply), meta)

        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p-ready'] = 'ready', []
        await worker.record_send_reqs(allocation)
        allocation.reqs_to_send['p-ready'] = 'ready', [[1]]
        await worker.record_send_reqs(allocation)
        original = asyncio.create_task(pull('original', 'late', [[2]]))
        while 'late' not in worker.reqs_need_send:
            await asyncio.sleep(0)
        await pull('release', 'late', [])
        assert responses['release'].ok_reqs == ['release']
        if cancel_after_release:
            cancel = m.core.MooncakeConnectorMetadata()
            cancel.reqs_not_processed = {'late'}
            await worker.record_send_reqs(cancel)
        other = asyncio.create_task(pull('other', 'other', [[2]]))
        while 'other' not in worker.reqs_need_send:
            await asyncio.sleep(0)
        await pull('normal', 'ready', [[2]])
        await original
        assert responses['original'].err_reqs == ['original']
        assert responses['normal'].ok_reqs == ['normal']
        assert not other.done() and 'late' not in worker.reqs_need_send
        assert (worker.get_finished()[0] or set()) == {'p-ready'}
        await pull('release-other', 'other', [])
        await other
        assert responses['other'].err_reqs == ['other']

    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 30)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize('register_first', [False, True])
def test_failed_pull_retires_while_batch_sibling_waits(cpu_sender, monkeypatch, register_first):
    async def run():
        worker = cpu_sender
        worker.sender_loop = asyncio.get_running_loop()
        worker._sender_executor = None
        worker._send_blocks = lambda *args: 'Mooncake transfer engine returned 1'
        native_build = worker._build_transfer_params

        async def build(ready, *args, descriptor_spans):
            if [req for req, _ in ready] == ['a']:
                descriptor_spans['a'] = slice(0, 1)
                return [1], [2], [1], [], None  # Drive Core's transfer-engine error branch.
            return await native_build(ready, *args, descriptor_spans=descriptor_spans)
        worker._build_transfer_params = build

        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p-b'] = 'tid-b', []
        if register_first:
            allocation.reqs_to_send['p-a'] = 'tid-a', []
        await worker.record_send_reqs(allocation)
        responses = asyncio.Queue()

        async def reply(parts):
            responses.put_nowait(msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse))

        async def pull(requests):
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, requests, [], [], [])
            await worker.send_kv_to_decode(b'peer', NS(send_multipart=reply), meta)

        batch = asyncio.create_task(pull({'a': ('tid-a', [[2]]), 'b': ('tid-b', [[2]])}))
        while not getattr(worker.reqs_need_send.get('tid-b'), 'hcu_pull_pending', False):
            await asyncio.sleep(0)
        publication = m.core.MooncakeConnectorMetadata()
        publication.reqs_to_send['p-a'] = 'tid-a', [[1]]
        await worker.record_send_reqs(publication)
        failure = await responses.get()
        assert failure.status == m.core.MooncakeXferResponseStatus.CONTINUE
        assert failure.err_reqs == ['a'] and 'transfer engine' in failure.err_msg
        await pull({'release': ('tid-a', [])})
        assert (await responses.get()).ok_reqs == ['release']
        assert (worker.get_finished()[0] or set()) == {'p-a'}
        assert not (worker.get_finished()[0] or set()) and not batch.done()
        publication.reqs_to_send = {'p-b': ('tid-b', [[1]])}
        await worker.record_send_reqs(publication)
        await batch
        assert (await responses.get()).ok_reqs == ['b']
        assert (worker.get_finished()[0] or set()) == {'p-b'}

    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 30)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_late_legacy_releases_do_not_starve_ready_payload(cpu_sender, monkeypatch):
    async def run():
        worker = cpu_sender
        slots = asyncio.Semaphore(20)

        async def pull(tid, blocks):
            async def ack(parts):
                response = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)
                assert response.ok_reqs == [tid]

            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {tid: (tid, blocks)}, [], [], [])
            async with slots:
                await worker.send_kv_to_decode(b'peer', NS(send_multipart=ack), meta)

        retired = [f'legacy-{i}' for i in range(20)]
        allocation = m.core.MooncakeConnectorMetadata()
        for tid in [*retired, 'ready']:
            allocation.reqs_to_send[tid] = tid, []
        await worker.record_send_reqs(allocation)
        for tid in allocation.reqs_to_send:
            allocation.reqs_to_send[tid] = tid, [[1]]
        await worker.record_send_reqs(allocation)
        await asyncio.gather(*(pull(tid, [[2]]) for tid in retired))
        assert (worker.get_finished()[0] or set()) == set(retired)

        await asyncio.gather(*(pull(tid, []) for tid in retired), pull('ready', [[2]]))
        assert (worker.get_finished()[0] or set()) == {'ready'}
        assert not worker.reqs_need_send

    # Any release waiting in Core would outlive the entire test.
    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 30)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


@pytest.mark.parametrize('pending_payload', [False, True])
def test_legacy_release_survives_long_prefill_after_registration(monkeypatch, pending_payload):
    async def run():
        worker = bare_worker()
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker.transfer_topo = NS(handshake_target_ranks=lambda _: [0], local_replicates_kv_cache=True)
        worker.opaque_packed_storages = set()
        worker._encoder = msgspec.msgpack.Encoder()
        worker._prepare_transfer_regions = lambda _: ([], m.PeerRegions([], 0), None)
        worker.kv_cache_config = NS(transfer_groups=[])
        responses = {}

        async def reply(parts):
            responses[parts[0]] = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)

        tid = 'xfer-legacy'
        async def pull(peer, blocks):
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {peer: (tid, blocks)}, [], [], [])
            await worker.send_kv_to_decode(peer.encode(), NS(send_multipart=reply), meta)

        if pending_payload:
            pending = asyncio.create_task(pull('first-data', [[2]]))
            while tid not in worker.reqs_need_send:
                await asyncio.sleep(0)
        await pull('release', [])
        assert responses[b'release'].ok_reqs == ['release']
        if pending_payload:
            await pending
            assert responses[b'first-data'].err_reqs == ['first-data']
        assert not worker.reqs_need_send
        await pull('data', [[2]])
        assert responses[b'data'].err_reqs == ['data']
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p'] = tid, []
        await worker.record_send_reqs(allocation)
        await asyncio.sleep(0.05)  # Publication follows the unregistered intent's TTL.
        await pull('data', [[2]])
        assert responses[b'data'].err_reqs == ['data']
        assert not (worker.get_finished()[0] or set())
        allocation.reqs_to_send['p'] = tid, [[1]]
        await worker.record_send_reqs(allocation)
        assert (worker.get_finished()[0] or set()) == {'p'}
        assert not (worker.get_finished()[0] or set()) and not worker.reqs_need_send

    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0.02)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_seeded_release_can_arrive_while_local_registration_is_still_queued():
    async def run():
        worker = bare_worker()
        worker.is_kv_producer = True
        worker.sender_loop = asyncio.get_running_loop()
        worker.reqs_need_send = {}
        worker._encoder = msgspec.msgpack.Encoder()
        worker.finished_sending_reqs = set()
        tid = 'xfer-seeded-queued'
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['p'] = tid, []
        worker.start_load_kv(allocation)
        assert tid not in worker.reqs_need_send

        async def ack(parts):
            response = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)
            assert response.ok_reqs == ['release']
        meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {'release': (tid, [])}, [], [], [])
        await worker.send_kv_to_decode(b'peer', NS(send_multipart=ack), meta)
        assert not worker.finished_sending_reqs
        publication = m.core.MooncakeConnectorMetadata()
        publication.reqs_to_send['p'] = tid, [[7]]
        await worker.record_send_reqs(publication)
        assert worker.finished_sending_reqs == {'p'} and not worker.reqs_need_send
    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize('prefix', ['xfer-seeded-', 'xfer-legacy-'])
@pytest.mark.parametrize('outcome', ['publish', 'cancel', 'expire'])
def test_release_before_any_registration_is_bounded(monkeypatch, outcome, prefix):
    async def run():
        worker = bare_worker()
        worker.reqs_need_send = {}
        worker.finished_sending_reqs = set()
        worker._encoder = msgspec.msgpack.Encoder()
        replies = []

        async def ack(parts):
            replies.append(msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse))

        async def release(tid):
            meta = m.core.MooncakeXferMetadata('localhost', 1, 1, 0, {'d': (tid, [])}, [], [], [])
            await worker.send_kv_to_decode(b'peer', NS(send_multipart=ack), meta)
            return replies[-1]

        tid = prefix + 'before-allocation'
        assert (await release(tid)).ok_reqs == ['d']
        timer = worker._early_seeded_releases[tid]
        assert (await release(tid)).ok_reqs == ['d']
        assert worker._early_seeded_releases == {tid: timer}
        assert (await release('xfer-seeded-other')).err_reqs == ['d']
        assert not worker.reqs_need_send
        metadata = m.core.MooncakeConnectorMetadata()
        if outcome == 'publish':
            metadata.reqs_to_send['p'] = tid, []
            await worker.record_send_reqs(metadata)
            assert timer.cancelled() and worker.reqs_need_send[tid].hcu_release_requested
            metadata.reqs_to_send['p'] = tid, [[7]]
            await worker.record_send_reqs(metadata)
            assert worker.finished_sending_reqs == {'p'}
        elif outcome == 'cancel':
            metadata.reqs_not_processed = {tid}
            await worker.record_send_reqs(metadata)
            assert timer.cancelled() and not worker.finished_sending_reqs
        else:
            await asyncio.sleep(0.05)
            assert not worker.finished_sending_reqs
        assert not worker._early_seeded_releases and not worker.reqs_need_send

    monkeypatch.setattr(m, 'MAX_EARLY_RELEASES', 1)
    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0.02 if outcome == 'expire' else 5)
    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_mixed_prefill_cancellation_batch_publishes_and_cleans_every_registered_request():
    async def run():
        worker = bare_worker()
        worker.reqs_need_send = {}
        allocation = m.core.MooncakeConnectorMetadata()
        allocation.reqs_to_send['cancel-after'] = 'xfer-seeded-cancel-after', []
        allocation.reqs_to_send['publish'] = 'xfer-seeded-publish', []
        await worker.record_send_reqs(allocation)
        batch = m.core.MooncakeConnectorMetadata()
        batch.reqs_not_processed = dict.fromkeys(('xfer-seeded-cancel-before', 'xfer-seeded-cancel-after'))
        batch.reqs_to_send['publish'] = 'xfer-seeded-publish', [[7]]
        await worker.record_send_reqs(batch)
        assert set(worker.reqs_need_send) == {'xfer-seeded-publish'}
        expected = worker.reqs_need_send['xfer-seeded-publish']
        assert expected.ready.is_set() and expected.local_block_ids == [[7]]
        assert len(batch.reqs_not_processed) == 2

    asyncio.run(run())


@pytest.mark.parametrize('fail_rank,release_protocol,release_before_publication,raise_on_transfer', [
    (None, None, False, False), (2, None, False, False), (None, "seeded", False, False),
    (0, "seeded", False, False), (None, "seeded", True, False), (0, "seeded", False, True),
    (None, "legacy", False, False), (0, "legacy", False, True), (None, "legacy", True, False),
])
def test_real_zmq_eight_peer_pull_with_cpu_transfer_engine(
        fail_rank, release_protocol, release_before_publication, raise_on_transfer):
    """Exercise Core's actual serialized pull/send/ACK path, no RDMA or GPU."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request, RequestStatus

    with_releases = release_protocol is not None

    async def run():
        ctx = zmq.asyncio.Context()
        pool = ThreadPoolExecutor(max_workers=4)
        decoder = bare_worker()
        decoder.async_zmq_ctx = ctx
        decoder.hostname, decoder.rpc_port = '127.0.0.1', 1234
        decoder._encoder = msgspec.msgpack.Encoder()
        decoder._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        decoder._acked_layout_peers = set()
        decoder._kv_layout_id = 77
        plan, dest = allocated(0, False)
        decoder.kv_cache_config = plan
        regions, _ = m.describe_caches(plan, dest)
        for attr, field in [('kv_caches_base_addr','base_addr'), ('block_len_per_layer','block_len'),
                            ('kv_block_len_per_layer','kv_block_len'), ('registered_layer_names','layer_name'),
                            ('registered_layer_indices','layer_index'), ('registered_group_indices','group_index')]:
            setattr(decoder, attr, [getattr(r, field) for r in regions])
        decoder.region_shared_groups = [() for _ in regions]
        decoder.region_row_offsets = [-1 for _ in regions]
        scheduler = bare_scheduler()
        scheduler.is_kv_producer, scheduler.is_kv_consumer = False, True
        scheduler._has_compressor_state = True
        scheduler._is_hma_required = True
        scheduler.kv_cache_config = plan
        scheduler.blocks_per_sw = [0] * len(plan.transfer_groups)
        scheduler._reqs_need_recv = {}

        def request(request_id, transfer_id):
            req = Request(request_id, list(range(8)), SamplingParams(max_tokens=4), None)
            req.kv_transfer_params = dict(do_remote_prefill=True, transfer_id=transfer_id,
                remote_engine_id='p', remote_bootstrap_addr='http://unused')
            return req

        data_id = 'xfer-seeded-data' if release_protocol == 'seeded' else 'x'
        scheduler.update_state_after_alloc(request('d', data_id),
            NS(get_unhashed_block_ids_all_groups=lambda: ([4], [5], [6])), 7)
        senders = {data_id: 'p-request'}
        if with_releases:
            # A rejected, Router-owned seeded stream and its compensating
            # notification refer to the same live producer blocks on all peers.
            seeded = request('d-seeded', 'xfer-seeded-abort')
            seeded.kv_transfer_params[m.FIRST_TOKEN_KEY] = dict(version=1, token_id=17, prompt_tokens=8)
            seeded.sampling_params.extra_args = {m.ROUTER_RELEASE_BEFORE_ALLOC: 'xfer-seeded-abort'}
            seeded.abort_immediately = True
            seeded.status = RequestStatus.FINISHED_ABORTED
            scheduler.on_new_request(seeded)
            assert scheduler.request_finished(seeded, ()) == (False, None)
            assert 'd-seeded' not in scheduler._reqs_need_recv
            abort = request('d-abort', 'xfer-seeded-abort')
            abort.kv_transfer_params[m.FIRST_TOKEN_KEY] = dict(version=1, release_only=True)
            abort.status = RequestStatus.FINISHED_ABORTED
            assert scheduler.request_finished(abort, ()) == (False, None)
            scheduler.update_state_after_alloc(request('d-prefix', 'xfer-seeded-prefix'), None, 0)
            senders.update({'xfer-seeded-abort': 'p-abort', 'xfer-seeded-prefix': 'p-prefix'})
        metadata = scheduler.build_connector_meta(NS(kv_checksums_to_send={}, total_num_scheduled_tokens=0))
        pulls = metadata.reqs_to_recv['p']
        assert pulls['d'].local_block_ids == [[4], [5], [6]]
        assert all(pull.local_block_ids == [] for req_id, pull in pulls.items() if req_id != 'd')
        counts = [0] * 8
        producers, sockets, tasks, addresses, keepalive = [], [], [], [], []
        last_release = asyncio.Event()
        writing, resume_write = asyncio.Event(), threading.Event()
        waiting_for_publication = asyncio.Event()
        owner_zero_replies = []
        owner_metadata = {}
        loop = asyncio.get_running_loop()

        class PublicationEvent(asyncio.Event):
            async def wait(self):
                waiting_for_publication.set()
                return await super().wait()

        async def serve(worker, sock, rank):
            identity, encoded = await sock.recv_multipart()
            if rank == 7:
                await last_release.wait()
            if fail_rank is None:
                worker._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
                await worker._grant_message(identity, sock, encoded)  # OPEN
                identity, encoded = await sock.recv_multipart()
                command = msgspec.msgpack.decode(encoded, type=m.fence.Command)
                owner_metadata[rank] = worker._xfer_meta_decoder.decode(command.data)
                async def relay(parts):
                    if rank == 0:
                        owner_zero_replies.append(wire_result(parts[1]))
                    await sock.send_multipart(parts)
                await (await worker._grant_message(identity, NS(send_multipart=relay), encoded))
                return
            meta = msgspec.msgpack.decode(encoded, type=m.core.MooncakeXferMetadata)
            owner_metadata[rank] = meta
            assert meta.req_blocks == {req_id: (pull.transfer_id, pull.local_block_ids)
                                       for req_id, pull in pulls.items()}
            async def send(parts):
                if rank == 0:
                    owner_zero_replies.append(
                        msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse))
                await sock.send_multipart(parts)
            await worker.send_kv_to_decode(identity, NS(send_multipart=send), meta)

        receive = (decoder if fail_rank is None else super(m.OwnerWorker, decoder)).receive_kv_from_single_worker
        receivers = {}

        async def track_receive(addr, metas):
            receivers[addr] = asyncio.current_task()
            tasks.append(receivers[addr])
            await receive(addr, metas)

        decoder.receive_kv_from_single_worker = track_receive
        try:
            for rank in range(8):
                worker = bare_worker()
                worker.kv_cache_config, caches = allocated(rank, True)
                keepalive.append(caches)
                all_regions, worker._manifest = m.describe_caches(worker.kv_cache_config, caches)
                worker._regions = [r for r in all_regions if m.transfer_owner(r.layer_name, (2,8,14,20), 8, True) == rank]
                for region in worker._regions:
                    block = [1,2,3][region.group_index]
                    caches[region.layer_name][block].fill_(rank + 21)
                def transfer(remote, srcs, dsts, sizes, rank=rank):
                    counts[rank] += len(sizes)
                    if with_releases and rank == 0 and not release_before_publication:
                        loop.call_soon_threadsafe(writing.set)
                        assert resume_write.wait(10)
                    if rank == fail_rank:
                        if raise_on_transfer:
                            raise RuntimeError('injected transfer engine exception')
                        return 1
                    for src, dst, size in zip(srcs, dsts, sizes):
                        ctypes.memmove(dst, src, size)
                    return 0
                worker.transfer_backend = m.core.TransferEngineBackend(
                    engine_cls=lambda: NS(
                        initialize=lambda *_: 0, get_rpc_port=lambda: 1234,
                        batch_transfer_sync_write=transfer),
                    hostname='127.0.0.1', protocol='tcp', device_name='')
                worker.transfer_topo = NS(handshake_target_ranks=lambda _: [0], local_replicates_kv_cache=True)
                worker.opaque_packed_storages = set()
                worker._encoder = msgspec.msgpack.Encoder()
                worker.sender_loop = asyncio.get_running_loop()
                worker._sender_executor = pool
                worker.finished_sending_reqs = set()
                ready = asyncio.Event(); ready.set()
                worker.reqs_need_send = {tid: m.OwnerSendBlockMeta(pid, tid, [[1], [2], [3]], ready)
                                         for tid, pid in senders.items()}
                if rank == 0 and release_before_publication:
                    worker.reqs_need_send[data_id].ready = PublicationEvent()
                sock = ctx.socket(zmq.ROUTER)
                port = sock.bind_to_random_port('tcp://127.0.0.1')
                addresses.append(f'tcp://127.0.0.1:{port}')
                producers.append(worker); sockets.append(sock)
                tasks.append(asyncio.create_task(serve(worker, sock, rank)))
            decoder._owner_peers = {'p': addresses}
            decoder._remote_agents = {'p': {}}
            await decoder._start_load_kv(metadata.reqs_to_recv)
            assert all(pull.pull_tasks_count == 8 for pull in pulls.values())
            await asyncio.sleep(0)  # Register the tasks created by OwnerWorker.receive_kv.
            if with_releases:
                blocked = waiting_for_publication if release_before_publication else writing
                await asyncio.wait_for(blocked.wait(), timeout=5)
                class Peer:
                    async def send_multipart(self, parts):
                        self.response = msgspec.msgpack.decode(parts[1], type=m.core.MooncakeXferResponse)
                peer = Peer()
                retry = copy.copy(owner_metadata[0])
                retry.req_blocks = {'fallback': (data_id, [])}
                await producers[0].send_kv_to_decode(b'peer', peer, retry)
                assert peer.response.ok_reqs == ['fallback']
                frees = (producers[0].get_finished()[0] or set())
                assert 'p-request' not in frees
                senders_at_barrier = frees
                if release_before_publication:
                    publication = m.core.MooncakeConnectorMetadata()
                    publication.reqs_to_send['p-request'] = data_id, [[1], [2], [3]]
                    await producers[0].record_send_reqs(publication)
                    assert data_id in producers[0].reqs_need_send
                else:
                    assert producers[0].reqs_need_send[data_id].sending == 1
                    resume_write.set()
            await asyncio.wait_for(asyncio.gather(*(receivers[addr] for addr in addresses[:-1])), timeout=15)
            assert all(pull.pull_tasks_count == 1 for pull in pulls.values())
            assert not decoder.finished_recving_reqs
            last_release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=15)
            assert decoder.finished_recving_reqs == {'d'}
            assert all(pull.pull_tasks_count == 0 for pull in pulls.values())
            assert pulls['d'].failed == (fail_rank is not None or release_before_publication)
            assert not any(pull.failed for req_id, pull in pulls.items() if req_id != 'd')
            if release_before_publication:
                assert owner_zero_replies[-1].err_reqs == ['d']
            for rank, worker in enumerate(producers):
                expected_frees = set(senders.values())
                if rank == 0 and with_releases:
                    expected_frees -= senders_at_barrier
                    assert 'p-request' in expected_frees
                if rank == 0 and release_before_publication:
                    assert counts[rank] == 0
                    assert worker.finished_sending_reqs == expected_frees
                    assert not worker.reqs_need_send
                    continue
                assert counts[rank] == len(worker._regions)
                if rank != fail_rank:
                    assert worker.finished_sending_reqs == expected_frees
                    assert not worker.reqs_need_send
                    for region in worker._regions:
                        assert torch.all(dest[region.layer_name][[4,5,6][region.group_index]] == rank+21)
                elif with_releases:
                    # Even when the copy failed, the pending release is now safe.
                    assert worker.finished_sending_reqs == expected_frees
                    assert not worker.reqs_need_send
                else:
                    assert not worker.finished_sending_reqs
                    assert worker.reqs_need_send['x'].sending == 0
            if with_releases:
                assert (producers[0].get_finished()[0] or set()) == set(senders.values()) - senders_at_barrier
                assert not (producers[0].get_finished()[0] or set())
            if release_protocol == 'seeded':
                retry.req_blocks = {'stale-data': (data_id, [[4], [5], [6]]),
                                    'late-release': (data_id, [])}
                await producers[0].send_kv_to_decode(b'peer', peer, retry)
                assert peer.response.err_reqs == ['stale-data']
                assert peer.response.ok_reqs == ['late-release']
                assert not producers[0].reqs_need_send
            assert not torch.cuda.is_initialized()
        finally:
            resume_write.set()
            last_release.set()
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for sock in sockets: sock.close(0)
            pool.shutdown(wait=True)
            del decoder.async_zmq_ctx
            ctx.destroy(linger=0)
    asyncio.run(run())


@pytest.mark.parametrize('split', [False, True])
def test_live_http_bootstrap_preserves_router_schema_and_discovers_all_owners(split):
    """Real HTTP discovery: native router topology and independent PCP manifest."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_utils import (
        MooncakeBootstrapServer, RegisterWorkerPayload,
    )

    async def run():
        server = m.OwnerBootstrap('127.0.0.1', 0)
        server.start()
        url = f'http://127.0.0.1:{server.port}'
        regs = registrations(split)
        try:
            async with m.httpx.AsyncClient(trust_env=False) as client:
                for endpoint in ('/query', m.OWNER_QUERY_PATH):
                    assert (await client.get(url + endpoint)).status_code == 503
                for reg in regs[:-1]:
                    response = await client.post(url + '/register', json=reg.model_dump())
                    response.raise_for_status()
                for endpoint in ('/query', m.OWNER_QUERY_PATH):
                    assert (await client.get(url + endpoint)).status_code == 503
                response = await client.post(url + '/register', json=regs[-1].model_dump())
                response.raise_for_status()
                topology = (await client.get(url + '/query')).json()
                # Compare with Core's real standard HTTP response, not a duplicate
                # implementation of the Router's expected serialization.
                native = MooncakeBootstrapServer('127.0.0.1', 0)
                native.start()
                try:
                    response = await client.post(
                        f'http://127.0.0.1:{native.port}/register',
                        json=RegisterWorkerPayload(engine_id='p', dp_rank=0,
                            tp_rank=0, pp_rank=0, addr=regs[0].addr).model_dump())
                    response.raise_for_status()
                    expected = (await client.get(
                        f'http://127.0.0.1:{native.port}/query')).json()
                finally:
                    native.shutdown()
                assert topology == expected
                assert list(map(int, topology)) == [0]
                owners = (await client.get(url + m.OWNER_QUERY_PATH)).json()
                assert m.validate_peers(owners, regs[0].manifest) == (
                    'p', [reg.addr for reg in regs])

            worker = bare_worker()
            worker._manifest = regs[0].manifest
            worker._owner_peers = {}
            worker._remote_agents = {}
            ready = asyncio.Event()
            worker._pending_bootstrap_queries = {url: ready}
            await worker._connect_to_prefiller_bootstrap(url)
            assert ready.is_set()
            assert url not in worker._pending_bootstrap_queries
            assert worker._owner_peers == {'p': [reg.addr for reg in regs]}
            assert worker._remote_agents == {'p': {}}
        finally:
            server.shutdown()
        assert not torch.cuda.is_initialized()

    asyncio.run(run())


@pytest.mark.parametrize('token', [2, 3, 9])
def test_truncated_prefill_stop_token_still_hands_off_real_state(token):
    """The token sampled at N-1 is discarded; even EOS must release KV to D."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.core.sched.utils import check_stop
    scheduler = bare_scheduler()
    scheduler._has_compressor_state = True
    scheduler._has_mamba = scheduler._bounded_replay = False
    scheduler.is_kv_consumer = False
    scheduler._reqs_need_send = {}
    scheduler._reqs_not_processed = set()
    scheduler.get_sw_clipped_blocks = lambda blocks: [group[-2:] for group in blocks]
    sampling = SamplingParams(max_tokens=16, stop_token_ids=[3])
    sampling._eos_token_id = 2
    request = Request('p', list(range(8)), sampling, None)
    request.kv_transfer_params = {'do_remote_decode': True, 'transfer_id': 'x'}
    scheduler.on_new_request(request)
    assert request.num_prompt_tokens == 7
    request.append_output_token_ids(token)
    assert check_stop(request, 16384)
    status = request.status
    assert status == (RequestStatus.FINISHED_LENGTH_CAPPED if token == 9
                      else RequestStatus.FINISHED_STOPPED)
    delayed, response = scheduler.request_finished(request, ([1, 2, 3], [4]))
    assert delayed and response is None
    assert scheduler._reqs_need_send['p'] == (request, [[2, 3], [4]])
    assert not scheduler._reqs_not_processed
    assert request.status == status
    assert request.sampling_params is sampling
    assert sampling.eos_token_id == 2 and sampling.stop_token_ids == [3]
    assert not sampling.ignore_eos
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('status_name,truncated', [
    ('FINISHED_STOPPED', False), ('FINISHED_ABORTED', True),
    ('FINISHED_ERROR', True),
])
def test_non_handoff_stops_and_aborts_keep_native_cleanup(status_name, truncated):
    from vllm.v1.request import RequestStatus
    scheduler = bare_scheduler()
    scheduler._has_compressor_state = True
    scheduler.is_kv_consumer = False
    scheduler._reqs_need_send = {}
    scheduler._reqs_not_processed = set()
    request = NS(request_id='p', status=getattr(RequestStatus, status_name),
                 kv_transfer_params={'do_remote_decode': True, 'transfer_id': 'x',
                                     '_p_side_truncated': truncated})
    assert scheduler.request_finished(request, ([1],)) == (False, None)
    assert scheduler._reqs_not_processed == {'x'}
    assert not scheduler._reqs_need_send


def first_token_scheduler(producer):
    scheduler = bare_scheduler()
    scheduler.engine_id = 'p-engine'
    scheduler.is_kv_producer = producer
    scheduler.is_kv_consumer = not producer
    scheduler._has_mamba = False
    scheduler._has_compressor_state = True
    scheduler._bounded_replay = True
    scheduler._reqs_need_send = {}
    scheduler._reqs_need_recv = {}
    scheduler._reqs_not_processed = set()
    scheduler._is_hma_required = False
    return scheduler


@pytest.mark.parametrize('finished_by_stop', [False, True])
def test_first_token_producer_uses_complete_prompt(monkeypatch, finished_by_stop):
    monkeypatch.delenv('VLLM_HCU_MOONCAKE_FIRST_TOKEN', raising=False)
    scheduler = first_token_scheduler(producer=True)
    scheduler._draft_context = True
    scheduler.kv_cache_config = NS(transfer_group_ids=(0,), select_transfer_block_ids=lambda blocks: blocks)
    windows = []
    scheduler._select_draft_window = lambda raw, selected, request, boundary: windows.append(boundary)
    req = NS(kv_transfer_params={'do_remote_decode': True, 'transfer_id': 'r',
                                 'hcu_first_token': {'version': 1}},
             request_id='r', num_prompt_tokens=65, num_computed_tokens=65,
             output_token_ids=[19], status=m.core.RequestStatus.FINISHED_STOPPED
             if finished_by_stop else m.core.RequestStatus.FINISHED_LENGTH_CAPPED)
    scheduler.on_new_request(req)
    assert req.num_prompt_tokens == 65
    delayed, result = scheduler.request_finished(req, ([8, 9],))
    assert delayed is not finished_by_stop
    assert result['hcu_first_token'] == {'version': 1, 'token_id': 19,
                                         'prompt_tokens': 65, 'terminal': finished_by_stop,
                                         'producer_engine_id': 'p-engine'}
    assert windows == ([] if finished_by_stop else [65])


def test_first_token_consumer_uses_full_prompt_as_remote_context(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_MOONCAKE_FIRST_TOKEN', raising=False)
    scheduler = first_token_scheduler(producer=False)
    req = NS(kv_transfer_params={'do_remote_prefill': True, 'transfer_id': 'r',
                                 'hcu_first_token': {'version': 1, 'token_id': 19,
                                                     'prompt_tokens': 65}},
             request_id='r', num_prompt_tokens=65, abort_immediately=False, output_token_ids=[])
    req.append_output_token_ids = req.output_token_ids.append
    scheduler.on_new_request(req)
    scheduler.on_new_request(req)
    assert req.output_token_ids == [19]
    assert scheduler.get_num_new_matched_tokens(req, 64) == (1, True)
    assert scheduler.get_num_new_matched_tokens(req, 65) == (0, False)


@pytest.mark.parametrize('first_token', ['0', '1'])
def test_first_token_release_only_aborts_before_allocating(monkeypatch, first_token):
    monkeypatch.setenv('VLLM_HCU_MOONCAKE_FIRST_TOKEN', first_token)
    scheduler = first_token_scheduler(producer=False)
    req = NS(kv_transfer_params={'do_remote_prefill': True, 'transfer_id': 'r',
                                 'hcu_first_token': {'version': 1, 'release_only': True}},
             request_id='r-release', abort_immediately=False,
             status=m.core.RequestStatus.FINISHED_ABORTED)
    scheduler.on_new_request(req)
    assert req.abort_immediately
    assert scheduler.request_finished(req, ()) == (False, None)
    assert scheduler._reqs_need_recv['r-release'] == (req, [], 0)


@pytest.mark.parametrize('owner', [None, 'another-transfer', 'r'])
def test_preallocation_abort_only_defers_to_matching_router(owner):
    scheduler = first_token_scheduler(producer=False)
    req = NS(request_id='r-abort', abort_immediately=True,
             kv_transfer_params={'do_remote_prefill': True, 'transfer_id': 'r',
                                 'hcu_first_token': {'version': 1, 'token_id': 17, 'prompt_tokens': 2}},
             sampling_params=NS(extra_args={m.ROUTER_RELEASE_BEFORE_ALLOC: owner} if owner else {}),
             status=m.core.RequestStatus.FINISHED_ABORTED)
    scheduler.on_new_request(req)
    assert scheduler.request_finished(req, ()) == (False, None)
    assert scheduler._reqs_need_recv == ({} if owner == 'r' else {'r-abort': (req, [], 0)})
