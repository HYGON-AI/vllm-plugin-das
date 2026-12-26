"""CPU lifecycle contracts for cold-only TRA-170. No installed accelerator stack required."""
from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from enum import Enum, auto
import gc
from itertools import count
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch
import weakref


ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / 'adapter_extension').is_dir():
    ROOT = Path(__file__).resolve().parents[1] / 'vllm-hcu'
SOURCE = ROOT / 'adapter_extension/src/hcu_vllm_das'


def load_definitions(module, names, **bindings):
    """Compile the real classes with isolated Core and device bindings."""
    path = SOURCE / (module + '.py')
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if getattr(node, 'name', None) in names]
    assert {node.name for node in tree.body} == set(names)
    exec(compile(tree, str(path), 'exec'), bindings)
    return NS(**bindings)


def metadata(name=None, blocks=None, cancel=()):
    tables = {} if name is None else {name: (name, blocks)}
    return NS(reqs_to_send=tables, reqs_not_processed=set(cancel), reqs_to_recv={})


def send_meta(name):
    return NS(p_req_id=name, transfer_id=name, local_block_ids=[], ready=asyncio.Event(),
              expire_time=float('inf'), sending=0, sent=0, need_send=1)


def tick(loop):
    # Some CPU sandboxes deny asyncio's socketpair wake-up writes. A timer
    # keeps the real selector processing thread-safe callbacks there too.
    loop.call_later(0.002, tick, loop)


def SendBlockMeta(req_id, transfer_id, blocks, event):
    meta = send_meta(req_id)
    meta.transfer_id, meta.local_block_ids, meta.ready = transfer_id, blocks, event
    return meta


class CoreWorker:
    """Only the surrounding caller protocol. The offline replay can bind pinned Core."""

    async def record_send_reqs(self, meta):
        for name, (_, ids) in meta.reqs_to_send.items():
            if not ids:
                self.reqs_need_send.setdefault(name, SendBlockMeta(name, name, [], asyncio.Event()))
            else:
                send = self.reqs_need_send[name]
                send.local_block_ids = ids
                send.expire_time = time.perf_counter() + 90
                send.ready.set()
        for name in meta.reqs_not_processed:
            assert not self.reqs_need_send.pop(name).ready.is_set()

    def get_finished(self):
        sending, self.finished_sending_reqs = self.finished_sending_reqs, set()
        return sending or None, None

    async def fetch_finished_sending_reqs(self):
        for name, send in list(self.reqs_need_send.items()):
            if not send.sending and send.expire_time < time.perf_counter():
                self.finished_sending_reqs.add(name)
                del self.reqs_need_send[name]
        result, self.finished_sending_reqs = self.finished_sending_reqs, set()
        return result


def worker_fixture():
    from hcu_adapter.infra.native_namespace import bind_native
    clock = NS(monotonic=Mock(return_value=0))
    envs = NS(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480)
    core = NS(MooncakeConnectorWorker=CoreWorker, NULL_BLOCK_ID=0)
    cuda = NS(Event=Mock())
    fence = load_definitions('mooncake_write_grant', {'Registration'}, threading=threading, count=count)
    module = load_definitions('mooncake_layer_split', {
        'OwnerWorker', 'PeerRegions', '_GrantState', '_as_int64_block_array', '_build_owner_transfer_params_sync',
    }, core=core, bind_native=bind_native, OwnerSendBlockMeta=SendBlockMeta,
       torch=NS(cuda=cuda), time=clock, envs=envs, asyncio=asyncio,
       copy=copy, threading=threading, SEEDED_TRANSFER_PREFIX='seed:', fence=fence, Enum=Enum, auto=auto)
    worker = object.__new__(module.OwnerWorker)
    worker._registration = fence.Registration()
    worker._grant_state = module._GrantState.ACTIVE
    worker.is_kv_producer, worker.is_kv_consumer = True, False
    worker.reqs_need_send = {'p': send_meta('p'), 'q': send_meta('q')}
    worker._early_seeded_releases = {}
    worker.finished_sending_reqs = set()
    worker.xfer_stats = Mock()
    worker.tp_rank = 0
    return module, worker


class FenceTests(unittest.TestCase):
    def setUp(self):
        self.module, self.worker = worker_fixture()
        self.loop = self.worker.sender_loop = asyncio.new_event_loop()
        tick(self.loop)
        started = threading.Event()
        self.loop.call_soon(started.set)
        thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        thread.start()
        self.assertTrue(started.wait(10))
        self.addCleanup(self.loop.close)
        self.addCleanup(thread.join, 10)
        self.addCleanup(self.loop.call_soon_threadsafe, self.loop.stop)
        self.queried, self.release = threading.Event(), threading.Event()
        self.event = self.module.torch.cuda.Event.return_value
        self.event.query.side_effect = self.query
        self.event.synchronize.side_effect = AssertionError('unexpected worker synchronization')
        self.p = self.worker.reqs_need_send['p']

    def query(self):
        self.queried.set()
        return self.release.is_set()

    def drain(self, worker=None):
        if worker is None:
            worker = self.worker

        async def wait():
            while worker._tra170_publications or worker._tra170_send_lock.locked():
                await asyncio.sleep(0)
        asyncio.run_coroutine_threadsafe(wait(), self.loop).result(10)

    def assert_stopped(self):
        self.drain()
        for call in (self.worker.get_finished, lambda: self.worker.start_load_kv(metadata()),
                     self.worker.unregister_kv_caches):
            with self.assertRaisesRegex(RuntimeError, 'restart required') as raised:
                call()
            self.assertIs(raised.exception.__cause__, self.worker._tra170_send_error)
        self.assertFalse(self.p.ready.is_set())
        self.assertFalse(self.worker.finished_sending_reqs)
        self.assertIs(self.worker.reqs_need_send['p'], self.p)
        handoff = self.worker._publish_prefill_handoff(NS(tables={'p': ('p', [[1]])}))
        with self.assertRaisesRegex(RuntimeError, 'restart required'):
            asyncio.run_coroutine_threadsafe(handoff, self.loop).result(10)

    def test_fifo_including_registration_and_cancellation(self):
        w = self.worker
        w.start_load_kv(metadata('p', [[1]]))
        self.assertTrue(self.queried.wait(10))
        w.start_load_kv(metadata('new', []))
        w.start_load_kv(metadata(cancel=['q']))
        self.assertEqual(w.get_finished(), (None, None))
        self.assertEqual(set(w.reqs_need_send), {'p', 'q'})
        self.assertFalse(self.p.ready.is_set())
        self.release.set()
        self.drain()
        self.assertEqual(set(w.reqs_need_send), {'p', 'new'})
        self.assertTrue(self.p.ready.is_set())
        self.assertLess(self.p.expire_time, float('inf'))
        self.assertFalse(w.reqs_need_send['new'].ready.is_set())
        self.event.synchronize.assert_not_called()

    def test_empty_registration_failure_is_observed(self):
        self.worker.record_send_reqs = AsyncMock(side_effect=LookupError('registration'))
        self.worker.start_load_kv(metadata('new', []))
        self.assert_stopped()
        self.assertIsInstance(self.worker._tra170_send_error, LookupError)

    def test_poll_error_is_sticky(self):
        failure = patch.object(CoreWorker, "get_finished", side_effect=ValueError("poll"))
        failure.start()
        self.addCleanup(failure.stop)
        with self.assertRaisesRegex(RuntimeError, 'restart required'):
            self.worker.get_finished()
        with self.assertRaisesRegex(RuntimeError, 'restart required'):
            self.worker.start_load_kv(metadata('p', [[1]]))
        self.assertFalse(self.p.ready.is_set())

    def test_first_query_error(self):
        self.event.query.side_effect = OSError('GPU failed')
        self.worker.start_load_kv(metadata('p', [[1]]))
        self.assert_stopped()
        self.assertIsInstance(self.worker._tra170_send_error, OSError)

    def test_late_query_error(self):
        self.event.query.side_effect = [False, False, ValueError('lost event')]
        self.worker.start_load_kv(metadata('p', [[1]]))
        self.assert_stopped()
        self.assertIsInstance(self.worker._tra170_send_error, ValueError)

    def test_timeout_blocks_later_ready_and_cancel(self):
        w = self.worker
        w.start_load_kv(metadata('p', [[1]]))
        self.assertTrue(self.queried.wait(10))
        self.module.torch.cuda.Event.return_value = Mock(query=Mock(return_value=True))
        w.start_load_kv(metadata('q', [[2]]))
        w.start_load_kv(metadata(cancel=['p']))
        self.assertEqual(w.get_finished(), (None, None))
        self.module.time.monotonic.return_value = 90
        self.assert_stopped()
        self.assertIsInstance(w._tra170_send_error, TimeoutError)
        self.assertFalse(w.reqs_need_send['q'].ready.is_set())

    def test_future_cancelled(self):
        self.worker.start_load_kv(metadata('p', [[1]]))
        self.assertTrue(self.queried.wait(10))
        future, = self.worker._tra170_publications
        self.assertTrue(future.cancel())
        self.assert_stopped()

    def test_publish_failure_and_queryless_fallback(self):
        event = NS(record=Mock(), synchronize=Mock())
        self.module.torch.cuda.Event.return_value = event
        self.worker.record_send_reqs = AsyncMock(side_effect=KeyError('unregistered'))
        self.worker.start_load_kv(metadata('p', [[1]]))
        self.assert_stopped()
        event.synchronize.assert_called_once_with()
        self.assertIsInstance(self.worker._tra170_send_error, KeyError)

    def test_cold_replacement_has_fresh_fifo_and_cache(self):
        self.worker.start_load_kv(metadata('new', []))
        self.drain()
        self.worker._tra170_page_counts = ('old', {})
        fresh = object.__new__(self.module.OwnerWorker)
        fresh._registration = self.module.fence.Registration()
        fresh.is_kv_producer, fresh.is_kv_consumer = True, False
        fresh._early_seeded_releases = {}
        fresh.sender_loop = self.loop
        fresh.reqs_need_send = {}
        fresh.start_load_kv(metadata('fresh', []))
        self.assertIsNot(fresh._tra170_send_lock, self.worker._tra170_send_lock)
        self.assertIsNot(fresh._tra170_publications, self.worker._tra170_publications)
        self.assertFalse(hasattr(fresh, '_tra170_page_counts'))
        self.drain(fresh)
        fresh._check_sender()
        self.assertEqual(set(fresh.reqs_need_send), {'fresh'})


class TransferTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tick(asyncio.get_running_loop())

    def setUp(self):
        self.module, w = worker_fixture()
        self.worker = w
        w._write_slots = asyncio.Semaphore(1)
        self.send = w.reqs_need_send['p']
        self.send.local_block_ids = [[1]]
        self.send.ready.set()
        self.send.expire_time = 0
        w._draft_groups = {}
        w.kv_cache_config = NS(transfer_groups=[NS(kv_cache_spec=object())], kv_cache_tensors=[])
        w._lookup_peer_layout = lambda meta: ([], self.module.PeerRegions([], 1))
        w._producer_cache_is_replicated = lambda: True
        w.transfer_topo = NS(handshake_target_ranks=lambda size: [0])
        w.tp_size = w.pp_size = 1
        w.use_mla = True
        w.opaque_packed_storages = set()
        w._encoder = NS(encode=lambda response: response)
        w._send_blocks = Mock(return_value=0)
        self.sock = NS(send_multipart=AsyncMock())
        self.meta = NS(req_blocks={'d': ('p', [[1]])}, layout_id=1, kv_caches_base_addr=[],
                       remote_tp_rank=0, remote_tp_size=1, remote_pp_size=1,
                       registered_row_offsets=[], kv_block_lens=[], block_lens=[],
                       remote_hostname='peer', remote_port=1)
        self.pool = w._sender_executor = ThreadPoolExecutor(max_workers=1)
        self.release = threading.Event()
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.release.set)
        self.started = threading.Event()
        self.result = ([128], [256], [64], [], None)

    def block(self, *args):
        self.started.set()
        if not self.release.wait(10):
            raise TimeoutError('test barrier')
        return self.result

    async def pull(self):
        self.worker.sender_loop = asyncio.get_running_loop()
        batch = NS(meta=self.meta, outstanding={'d': self.send}, grant=None, stopping=False)
        return await self.worker._write_ready(batch, ['d'], self.worker._lookup_peer_layout(self.meta))

    async def owned_descriptors(self, *args, descriptor_spans):
        descriptor_spans['d'] = slice(0, 1)
        return self.result

    async def assert_expired_once(self):
        self.assertEqual((self.send.sending, self.send.sent), (0, 0))
        self.worker._send_blocks.assert_not_called()
        self.assertFalse(self.worker.finished_sending_reqs)
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), {'p'})
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), set())
        self.worker._check_sender()

    async def test_build_error_balances_pin(self):
        self.module.OwnerWorker._build_transfer_params.__globals__[
            '_build_owner_transfer_params_sync'] = Mock(side_effect=ArithmeticError('injected'))
        ok, rejected, error = await self.pull()
        self.assertEqual((ok, rejected), ([], ['d']))
        self.assertIn('injected', error)
        await self.assert_expired_once()

    async def test_executor_rejected(self):
        self.pool.shutdown()
        ok, rejected, error = await self.pull()
        self.assertEqual((ok, rejected), ([], ['d']))
        self.assertIn('descriptor build failed', error)
        await self.assert_expired_once()

    async def test_cancel_queued_build(self):
        occupied = self.pool.submit(self.block)
        submitted = asyncio.Event()
        submit = self.pool.submit

        def notify(*args):
            job = submit(*args)
            submitted.set()
            return job

        self.pool.submit = notify
        task = asyncio.create_task(self.pull())
        await asyncio.wait_for(submitted.wait(), 10)
        self.assertEqual(self.send.sending, 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.release.set()
        occupied.result(10)
        await self.assert_expired_once()

    async def test_cancel_running_build(self):
        self.module.OwnerWorker._build_transfer_params.__globals__[
            '_build_owner_transfer_params_sync'] = self.block
        task = asyncio.create_task(self.pull())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 10))
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), set())
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.release.set()
        await self.assert_expired_once()

    async def test_cancel_after_result_before_delivery(self):
        self.worker._build_transfer_params.__func__.__globals__[
            '_build_owner_transfer_params_sync'] = self.block
        task = asyncio.create_task(self.pull())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 10))
        self.release.set()
        # Single worker passed the build barrier while this loop is still busy.
        self.pool.submit(lambda: None).result(10)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.assert_expired_once()

    async def test_cancel_during_dma_keeps_pin_and_stops_worker(self):
        self.worker._build_transfer_params = self.owned_descriptors
        self.worker._send_blocks = self.block
        task = asyncio.create_task(self.pull())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 10))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual((self.send.sending, self.send.sent), (1, 0))
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), set())
        with self.assertRaisesRegex(RuntimeError, 'restart required'):
            self.worker.get_finished()
        self.sock.send_multipart.assert_not_awaited()
        self.release.set()

    async def test_dma_exception_cannot_be_expired_as_success(self):
        self.worker._build_transfer_params = self.owned_descriptors
        self.worker._send_blocks.side_effect = OSError('engine')
        with self.assertRaisesRegex(OSError, 'engine'):
            await self.pull()
        self.assertEqual((self.send.sending, self.send.sent), (1, 0))
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), set())
        with self.assertRaisesRegex(RuntimeError, 'restart required'):
            self.worker.get_finished()
        self.sock.send_multipart.assert_not_awaited()

    async def test_shutdown_joins_running_sender_job(self):
        job = self.pool.submit(self.block)
        self.assertTrue(await asyncio.to_thread(self.started.wait, 10))
        joining = threading.Event()
        shutdown = self.pool.shutdown

        def watch_shutdown(wait=True):
            if wait:
                joining.set()
            shutdown(wait=wait)

        self.worker.async_zmq_ctx = object()
        with patch.object(CoreWorker, 'shutdown', create=True,
                          side_effect=lambda: shutdown(wait=False)), patch.object(
                              self.pool, 'shutdown', side_effect=watch_shutdown):
            stop = asyncio.create_task(asyncio.to_thread(self.worker.shutdown))
            self.assertTrue(await asyncio.to_thread(joining.wait, 10))
            self.assertFalse(stop.done())
            self.release.set()
            await asyncio.wait_for(stop, 10)
        self.assertTrue(job.done())
        del self.worker.async_zmq_ctx

    async def test_success_returns_one_completion(self):
        self.module.OwnerWorker._build_transfer_params.__globals__[
            '_build_owner_transfer_params_sync'] = self.block
        self.release.set()
        await self.pull()
        self.worker._send_blocks.assert_called_once()
        self.assertEqual(self.send.sending, 0)
        self.assertNotIn('p', self.worker.reqs_need_send)
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), {'p'})
        self.assertEqual(await self.worker.fetch_finished_sending_reqs(), set())


class Rows:
    shape = (8, 2)
    device = NS(type='cuda', index=0)
    is_cuda = True

    def __init__(self):
        self.record_stream = Mock()

    def __getitem__(self, key):
        return self


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.gathered = Rows(), Rows()
        self.stream = Mock(device=self.gathered.device)
        self.main, self.done = Mock(), Mock()
        cuda = NS(device=lambda d: nullcontext(), Stream=Mock(return_value=self.stream), Event=Mock(return_value=self.done),
                  current_stream=Mock(return_value=self.main), stream=lambda s: nullcontext())
        self.group = NS(world_size=8, rank_in_group=0, all_gather=Mock(return_value=self.gathered))
        class NativeEngram:
            def prepare_embeddings(layer, ids):
                self.stream.wait_stream(self.main)
                ids.record_stream(self.stream)
                layer.embed_tokens.lookup(ids, layer.staged_rows, background=True)
                layer._prefetch_done.record(layer._prefetch_stream)

            def _finish_prefetch(layer, done):
                self.main.wait_event(done)

        self.module = load_definitions('v41_engram', {
            'HcuV41PcpEngram', '_engram_prefetch_streams', '_engram_prefetch_events',
            '_engram_prefetch_stream', '_wait_prefetch', '_drain_prefetch',
        }, RocmEngram=NativeEngram, native=NS(Engram=NativeEngram, _engram_lookup_thresholds=lambda dev: (None, None)), weakref=weakref, torch=NS(cuda=cuda, int32='int32'),
            _embedding_factory=lambda: None, get_pcp_group=Mock(return_value=self.group),
            active_prefill_pages=object, logger=Mock(),
            get_forward_context=lambda: NS(batch_descriptor=NS(num_tokens=1)))
        self.layer = object.__new__(self.module.HcuV41PcpEngram)
        self.layer.staged_rows = self.rows
        self.layer.embed_tokens = NS(_packed=Rows(), cpu_offload=True, n_hash_cols=2,
                                     _hcu_pcp_size=8, _hcu_pcp_rank=0, lookup=Mock())
        self.ids = NS(ndim=2, shape=(1, 2), dtype='int32', contiguous=Mock())
        self.events = self.module._engram_prefetch_events()

    def test_alternating_lookups_drain_once_per_device_stream(self):
        self.stream.cuda_stream = 42
        wrappers = [Mock(device=self.gathered.device, cuda_stream=0) for _ in range(8)]
        for current in wrappers:
            # current_stream() can return a fresh wrapper for the same handle.
            self.module.torch.cuda.current_stream.return_value = current
            for threshold in (None, 1):
                self.module.native._engram_lookup_thresholds = lambda dev, t=threshold: (None, t)
                self.layer.prepare_embeddings(self.ids)
        self.stream.synchronize.assert_not_called()
        self.assertFalse(any(s.synchronize.called for s in wrappers))
        del self.layer
        gc.collect()
        self.stream.synchronize.assert_called_once_with()
        self.assertEqual(sum(s.synchronize.call_count for s in wrappers), 1)

    def test_abandoned_prepare_drain_holds_mapped_table(self):
        self.layer.prepare_embeddings(self.ids)
        self.rows.record_stream.assert_called_once_with(self.stream)
        self.gathered.record_stream.assert_called_once_with(self.stream)
        self.stream.synchronize.assert_not_called()
        packed = weakref.ref(self.layer.embed_tokens._packed)
        alive = []
        self.stream.synchronize.side_effect = lambda: alive.append(packed() is not None)
        del self.layer
        gc.collect()
        self.assertEqual(alive, [True])
        self.assertIsNone(packed())
        self.assertEqual(len(self.events), 0)

    def test_failed_teardown_retains_mapped_storage(self):
        self.layer.prepare_embeddings(self.ids)
        packed = weakref.ref(self.layer.embed_tokens._packed)
        self.stream.synchronize.side_effect = RuntimeError('device error')
        del self.layer
        gc.collect()
        self.assertIsNotNone(packed())
        self.module.logger.exception.assert_called_once()
        self.assertFalse(self.events)

    def test_repeat_prepare_then_bad_shape(self):
        self.layer.prepare_embeddings(self.ids)
        self.layer.prepare_embeddings(self.ids)
        self.main.wait_event.assert_called_once_with(self.done)
        with self.assertRaises(ValueError):
            self.layer.embed(NS(ndim=2, shape=(2, 2)))
        self.assertEqual(self.main.wait_event.call_count, 2)
        self.assertEqual(len(self.events), 0)
        self.stream.synchronize.assert_not_called()

    def test_group_change_consumes_event_before_validation(self):
        self.layer.prepare_embeddings(self.ids)
        self.group.rank_in_group = 1
        with self.assertRaisesRegex(RuntimeError, 'membership'):
            self.layer.embed(self.ids)
        self.main.wait_event.assert_called_once_with(self.done)
        self.assertEqual(len(self.events), 0)

    def test_launch_error_drains_stream(self):
        self.layer.embed_tokens.lookup.side_effect = ValueError('launch')
        with self.assertRaisesRegex(ValueError, 'launch'):
            self.layer.prepare_embeddings(self.ids)
        self.stream.synchronize.assert_called_once_with()
        self.assertIsNone(self.layer._prefetch_stream)
        self.assertIsNone(self.layer._prefetch_done)
        self.assertIsNone(self.layer._hcu_prepared)
        self.assertEqual(len(self.events), 0)

    def test_event_record_error_and_failed_drain_block_reuse(self):
        self.done.record.side_effect = RuntimeError('record')
        self.stream.synchronize.side_effect = RuntimeError('drain')
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, 'drain'):
                self.layer.prepare_embeddings(self.ids)
        self.layer.embed_tokens.lookup.assert_called_once()
        self.assertIn(self.layer, self.events)
        self.stream.synchronize.side_effect = None
        self.done.record.side_effect = None
        self.layer.prepare_embeddings(self.ids)
        self.assertEqual(self.layer.embed_tokens.lookup.call_count, 2)


if __name__ == '__main__':
    unittest.main()
