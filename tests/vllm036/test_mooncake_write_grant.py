"""Exercise destination-page reuse with the pinned scheduler and real ZMQ sockets."""
import asyncio
import ctypes
import gc
import hashlib
import threading
import weakref
from unittest.mock import Mock
from types import SimpleNamespace
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor

import msgspec
import pytest
import zmq.asyncio
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from hcu_vllm_das import mooncake_layer_split as m
from test_dsa_cache_pools import request, scheduler_for
from test_mooncake_layer_split import bare_worker, cpu_sender, record_sender_pages


def test_ticket_is_single_use_even_after_retirement(monkeypatch):
    async def run():
        grants = m.fence.Grants()
        registration = m.fence.Registration()
        raw = b'original metadata'
        digest = hashlib.sha256(raw).digest()
        monkeypatch.setattr(m.fence, 'MAX_GRANTS', 1)
        ticket = grants.issue(digest, registration).ticket
        assert grants.issue(digest, registration).state == 'refused'
        assert grants.commit(ticket, b'other pages')[1].state == 'invalid'
        assert grants.cancel(ticket).state == 'closed'
        assert grants.commit(ticket, raw)[1].state == 'closed'
        assert m.fence.Grants().cancel(ticket).state == 'unknown'

        second = grants.issue(digest, registration).ticket
        assert second != ticket
        grant, _ = grants.commit(second, raw)
        assert grants.commit(second, raw)[1].state == 'pending'
        grant.writers.add('d')
        assert grants.finish(second, grant).state == 'unknown'
        assert grants.cancel(second).state == 'unknown'
        assert grants.issue(digest, registration).state == 'refused'

    asyncio.run(run())


@pytest.mark.parametrize('phase', [
    'queued', 'writing', 'cancel_receiver', 'lost_ack', 'ambiguous_error',
    'layout_exception', 'descriptor_exception', 'write_exception',
])
def test_timeout_fences_actual_scheduler_page_reuse(cpu_sender, monkeypatch, phase):
    async def run():
        before_write = phase in ('queued', 'layout_exception', 'descriptor_exception')
        uncertain = phase in ('ambiguous_error', 'write_exception')
        scheduler = scheduler_for(False, True)
        manager = scheduler.kv_cache_manager
        old, new = request('old', 128), request('new', 128)
        scheduler.add_request(old)
        assert manager.allocate_slots(old, 128) is not None
        tables = manager.get_blocks('old').get_block_ids()
        old.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        # Exhaust each pool. The replacement must receive the old allocation.
        for pool in manager.block_pool.pools:
            pool.get_new_blocks(pool.get_num_free_blocks())
        page = (ctypes.c_uint8 * (max(tables[0]) + 1))()
        cell = tables[0][0]
        producer, consumer = cpu_sender, bare_worker()
        consumer._encoder = producer._encoder
        consumer._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        producer._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        consumer._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
            'localhost', 1, 1, 0, {r: (p.transfer_id, p.local_block_ids) for r, p in pulls.items()},
            [], [], [])
        if phase == 'layout_exception':
            # Exercise Core's assertion on inconsistent layer names and indices.
            del producer._prepare_transfer_regions
            consumer._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
                'localhost', 1, 1, 0, {'old': ('t', tables)}, [123], [64], [64],
                registered_layer_names=['layer'], registered_layer_indices=[], registered_group_indices=[0])
        meta = m.OwnerPullReqMeta('old', 't', tables, 'p', '', pull_tasks_count=1)
        await record_sender_pages(producer, t=[])
        await record_sender_pages(producer, t=[[1]])
        producer.sender_loop = loop = asyncio.get_running_loop()
        producer._write_slots = asyncio.Semaphore(1)
        if phase == 'queued':
            await producer._write_slots.acquire()
        started, cancelled = asyncio.Event(), asyncio.Event()
        resume = threading.Event()
        copies = []

        async def descriptors(ready, metadata, *_, descriptor_spans):
            descriptor_spans['old'] = slice(0, 1)
            if phase == 'descriptor_exception':
                raise ValueError('injected descriptor failure')
            dst = metadata.req_blocks['old'][1][0][0]
            return [1], [dst], [1], [], None

        def write(_remote, _src, dst, _sizes):
            loop.call_soon_threadsafe(started.set)
            if phase in ('writing', 'cancel_receiver'):
                assert resume.wait(5)
            copies.append(dst[0])
            page[dst[0]] = 17
            if phase == 'write_exception':
                raise RuntimeError('injected failure after write submission')
            return int(phase == 'ambiguous_error')

        producer._build_transfer_params = descriptors
        producer._send_blocks = write
        ctx = consumer.async_zmq_ctx = zmq.asyncio.Context()
        router = ctx.socket(zmq.ROUTER)
        port = router.bind_to_random_port('tcp://127.0.0.1')
        addr = f'tcp://127.0.0.1:{port}'
        commits = []
        notifications, cancels = [], []
        jobs = []
        make_dealer = m.fence.dealer

        def dealer(worker, addr):
            sock = make_dealer(worker, addr)
            # A lost exception notification must not pass via the socket timeout.
            if not phase.endswith('_exception'):
                sock.setsockopt(zmq.RCVTIMEO, 250)
            return sock

        monkeypatch.setattr(m.fence, 'dealer', dealer)

        async def serve():
            while True:
                identity, raw = await router.recv_multipart()
                command = msgspec.msgpack.decode(raw, type=m.fence.Command)
                if command.operation == 'commit':
                    commits.append(raw)
                if command.operation == 'cancel':
                    cancels.append(command.ticket)
                    cancelled.set()
                job = await producer._grant_message(identity, transport, raw)
                if job:
                    jobs.append(job)

        class Transport:
            async def send_multipart(self, parts):
                frame = msgspec.msgpack.decode(parts[1], type=m.fence.Reply)
                if frame.state == 'unknown' and not cancelled.is_set():
                    notifications.append(frame.ticket)
                if phase != 'lost_ack' or frame.state != 'result':
                    await router.send_multipart(parts)

        transport = Transport()
        with ThreadPoolExecutor(1) as executor:
            producer._sender_executor = executor
            server = asyncio.create_task(serve())
            recv = asyncio.create_task(consumer.receive_kv_from_single_worker(addr, {'old': meta}))
            try:
                if not before_write:
                    await started.wait()
                scheduler.finish_requests('old', RequestStatus.FINISHED_ABORTED)
                if phase == 'cancel_receiver':
                    recv.cancel()
                    await asyncio.gather(recv, return_exceptions=True)
                if phase.endswith('_exception'):
                    await asyncio.wait_for(cancelled.wait(), 2)
                    ticket = msgspec.msgpack.decode(commits[0], type=m.fence.Command).ticket
                    assert notifications == [ticket] and cancels[0] == ticket
                else:
                    await cancelled.wait()
                assert manager.allocate_slots(new, 128) is None
                if phase in ('writing', 'cancel_receiver') or uncertain:
                    assert not consumer.finished_recving_reqs and consumer._failed_recv_reqs.empty()
                    assert consumer._invalid_block_ids.empty()
                    with pytest.raises(RuntimeError, match='not drained'):
                        consumer._registration.close()
                if uncertain:
                    # A transport error does not prove remote DMA has drained.
                    assert not recv.done()
                    assert producer.reqs_need_send['t'].sending == 1
                    with pytest.raises(RuntimeError, match='not drained'):
                        producer._registration.close()
                    assert producer._grants.cancel(msgspec.msgpack.decode(
                        commits[0], type=m.fence.Command).ticket).state == 'unknown'
                    return
                resume.set()
                if phase == 'cancel_receiver':
                    await asyncio.gather(*consumer._grant_recoveries)
                else:
                    await recv
                assert consumer._failed_recv_reqs.get_nowait() == 'old'
                output = KVConnectorOutput(finished_recving=consumer.get_finished()[1])
                assert output.finished_recving == {'old'}
                scheduler._update_from_kv_xfer_finished(output)
                assert manager.allocate_slots(new, 128) is not None
                assert list(map(set, manager.get_blocks('new').get_block_ids())) == list(map(set, tables))
                page[cell] = 93
                if phase == 'queued':
                    producer._write_slots.release()
                with dealer(consumer, addr) as peer:
                    await peer.send(commits[0])
                    assert (await m.fence.reply(peer)).state == 'closed'
                assert page[cell] == 93
                assert copies == ([] if before_write else [cell])
                assert not producer._registration.active and not producer._grants.live
                consumer._registration.close()
            finally:
                resume.set()
                server.cancel()
                recv.cancel()
                await asyncio.gather(server, recv, *jobs, return_exceptions=True)
                for task in list(consumer._grant_recoveries):
                    task.cancel()
                await asyncio.gather(*consumer._grant_recoveries, return_exceptions=True)
                router.close(0)
                del consumer.async_zmq_ctx
                ctx.term()
                if uncertain:
                    # The simulated process is gone; do not invoke Core's destructor.
                    del consumer._registration, producer._registration

    asyncio.run(asyncio.wait_for(run(), timeout=8))


@pytest.mark.parametrize('recompute', [False, True])
def test_seven_peer_outcomes_cannot_unblock_scheduler(monkeypatch, recompute):
    async def run():
        consumer = bare_worker()
        scheduler = scheduler_for(False, True)
        scheduler.recompute_kv_load_failures = recompute
        req = request('d', 128)
        scheduler.add_request(req)
        req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        req.num_computed_tokens = 64
        pull = m.OwnerPullReqMeta('d', 'x', [[1]], 'p', '', pull_tasks_count=8)
        consumer._encoder = msgspec.msgpack.Encoder()
        consumer._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        consumer._build_pull_metadata = lambda *a, **kw: ['layout']
        last = asyncio.Event()

        async def send(*args, **kwargs):
            pass

        async def reply(rank, ticket=None):
            if ticket is None:
                if rank == 0:
                    return m.fence.Reply('refused', '')
                return m.fence.Reply('issued', str(rank))
            if rank == 7:
                await last.wait()
            result = m.core.MooncakeXferResponse(m.core.MooncakeXferResponseStatus.FINISH, ok_reqs=['d'])
            return m.fence.Reply('result', ticket, consumer._encoder.encode(result))

        monkeypatch.setattr(m.fence, 'dealer', lambda _, addr: nullcontext(addr))
        monkeypatch.setattr(m.fence, 'send', send)
        monkeypatch.setattr(m.fence, 'reply', reply)
        peers = [asyncio.create_task(m.fence.receive(consumer, rank, {'d': pull})) for rank in range(8)]
        await asyncio.gather(*peers[:7])
        assert pull.pull_tasks_count == 1 and not consumer.finished_recving_reqs
        assert consumer._failed_recv_reqs.empty() and consumer._invalid_block_ids.empty()
        assert not scheduler._handle_failed_recving(set())
        assert req.num_computed_tokens == 64 and not scheduler.failed_recving_kv_req_ids
        last.set()
        await peers[-1]
        assert consumer.finished_recving_reqs == {'d'}
        failed = {consumer._failed_recv_reqs.get_nowait()}
        assert scheduler._handle_failed_recving(failed) == (set() if recompute else {'d'})
        assert req.num_computed_tokens == (0 if recompute else 64)
        assert consumer._failed_recv_reqs.empty()

    asyncio.run(run())


def test_commit_cannot_cross_memory_reregistration(cpu_sender):
    async def run():
        w = cpu_sender
        frames = []
        class Socket:
            async def send_multipart(self, parts):
                frames.append(msgspec.msgpack.decode(parts[1], type=m.fence.Reply))
        sock = Socket()
        w._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        raw = w._encoder.encode(m.core.MooncakeXferMetadata('host', 1, 1, 0, {'d': ('x', [[2]])}, [], [], []))
        async def message(op, ticket, data):
            cmd = m.fence.Command(op, w.engine_id, ticket, data)
            return await w._grant_message(b'peer', sock, w._encoder.encode(cmd))

        await message('open', '', hashlib.sha256(raw).digest())
        ticket = frames.pop().ticket
        w._registration.close()
        w._registration = m.fence.Registration()
        assert await message('commit', ticket, raw) is None
        assert frames.pop().state == 'closed'
        assert not w.reqs_need_send and not w._registration.active

    asyncio.run(run())


def test_sender_queue_capture_before_backpressure(cpu_sender):
    async def run():
        p = cpu_sender
        p.sender_worker_queue = asyncio.Queue(maxsize=1)
        queue = p.sender_worker_queue
        original = p._registration
        queue.put_nowait((b'one', b'first'))
        blocked = asyncio.create_task(queue.put((b'two', b'second')))
        await asyncio.sleep(0)
        assert not blocked.done()
        original.close()
        p._registration = m.fence.Registration(resumed=True)
        assert await queue.get() == (b'one', b'first', original)
        queue.task_done()
        await blocked
        assert await queue.get() == (b'two', b'second', original)
        queue.task_done()
        await queue.put((b'three', b'fresh'))
        assert await queue.get() == (b'three', b'fresh', p._registration)
        queue.task_done()
        await queue.join()

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize('order', ['keep_old', 'reuse', 'expire_then_reuse', 'mixed'])
def test_listener_binds_open_before_sender_dequeue(cpu_sender, order):
    async def run():
        p = cpu_sender
        p.hostname = '127.0.0.1'
        p.seen_base_addresses = []
        p._kv_unregistered = False
        p.sender_loop = asyncio.get_running_loop()
        p.sender_worker_queue = asyncio.Queue()
        p.num_sender_tasks = 1
        p._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        p.register_worker_with_bootstrap = lambda: asyncio.sleep(0)
        ready, resume = asyncio.Event(), asyncio.Event()
        sender = p._sender_worker

        async def paused_sender(sock):
            await resume.wait()
            await sender(sock)

        p._sender_worker = paused_sender

        async def publish(req, page):
            for blocks in ([], [[page]]):
                meta = m.core.MooncakeConnectorMetadata()
                meta.reqs_to_send[req] = ('t', blocks)
                await p.record_send_reqs(meta)

        await publish('old', 1)
        old = p._registration
        requests = {'release': ('t', [])}
        if order == 'mixed':
            requests['write'] = ('other', [[3]])
        raw = p._encoder.encode(m.core.MooncakeXferMetadata('host', 1, 1, 0, requests, [], [], []))
        with zmq.asyncio.Context() as ctx, ctx.socket(zmq.DEALER) as peer:
            p.async_zmq_ctx = ctx
            listener = asyncio.create_task(p._mooncake_sender_listener(ready))
            try:
                await ready.wait()
                peer.connect(f'tcp://{p.hostname}:{p.side_channel_port}')
                await m.fence.send(peer, 'open', p.engine_id, '' if order == 'mixed' else m.fence.CLEANUP_OFFER,
                                   hashlib.sha256(raw).digest(), release_id=b'a' * 16)
                while p.sender_worker_queue.empty():
                    await asyncio.sleep(0)
                assert not p._grants.live
                p.unregister_kv_caches()
                p.restore_kv_caches()
                resume.set()
                offer = await m.fence.reply(peer)
                assert offer.state == 'issued'
                assert p._grants.live[offer.ticket].registration is old
                if order != 'keep_old':
                    if order == 'expire_then_reuse':
                        p.reqs_need_send['t'].expire_time = 0
                        p._expire_sends()
                    else:
                        await publish('new', 2)
                    assert (p.get_finished()[0] or set()) == {'old'}
                await m.fence.send(peer, 'commit', p.engine_id, offer.ticket, raw)
                frame = await m.fence.reply(peer, offer.ticket)
                assert frame.state == 'result'
                result = msgspec.msgpack.decode(frame.result, type=m.core.MooncakeXferResponse)
                assert result.ok_reqs == ['release']
                assert (result.err_reqs or []) == (['write'] if order == 'mixed' else [])
                await p.sender_worker_queue.join()
                assert not p._early_seeded_releases and not p._grants.release_origins
                if order == 'keep_old':
                    assert (p.get_finished()[0] or set()) == {'old'}
                else:
                    if order == 'expire_then_reuse':
                        await publish('new', 2)
                    assert not (p.get_finished()[0] or set())
                    assert p.reqs_need_send['t'].local_block_ids == [[2]]
            finally:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)
                del p.async_zmq_ctx

    asyncio.run(asyncio.wait_for(run(), 5))


def test_release_origin_capacity_and_expiry(monkeypatch):
    async def run():
        grants = m.fence.Grants()
        monkeypatch.setattr(m.fence, 'MAX_RELEASE_ORIGINS', 1)
        monkeypatch.setattr(m.fence, 'MAX_GRANTS', 0)
        monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0.01)
        old = m.fence.Registration()
        digest, key = hashlib.sha256(b'open').digest(), b'a' * 16
        assert grants.issue(digest, old, release_id=key).state == 'refused'
        assert grants.issue(digest, old, release_id=b'b' * 16, cleanup_only=True).state == 'refused'
        old.close()
        new = m.fence.Registration(resumed=True)
        assert grants.issue(digest, new, release_id=key, release_retry=True).state == 'invalid'
        assert grants.release_origins[key][0] is old and not old.active
        await asyncio.sleep(0.03)
        assert not grants.release_origins
        assert grants.issue(digest, new, cleanup_only=True, release_id=key, release_retry=True).state == 'invalid'
        assert not grants.live

    asyncio.run(run())


@pytest.mark.parametrize('case', [
    'first_after_wake', 'refused', 'refused_before_alloc', 'lost_reply',
    'mixed_refused', 'mixed_split', 'lost_open',
])
def test_release_origin_survives_reopen(cpu_sender, monkeypatch, case):
    async def run():
        p, d = cpu_sender, bare_worker()
        p.seen_base_addresses = []
        p._kv_unregistered = False
        p._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        d._encoder = p._encoder
        d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        d._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
            'host', 1, 1, 0, {r: (v.transfer_id, v.local_block_ids) for r, v in pulls.items()}, [], [], [])

        async def publish(req, page):
            for blocks in ([], [[page]]):
                meta = m.core.MooncakeConnectorMetadata()
                meta.reqs_to_send[req] = ('t', blocks)
                await p.record_send_reqs(meta)

        def wake():
            p.unregister_kv_caches()
            p.restore_kv_caches()

        split = case == 'mixed_split'
        if split:
            # Force P to retry only the early release from a committed batch.
            monkeypatch.setattr(m, 'MAX_EARLY_RELEASES', 0)
        else:
            await publish('old', 1)
        if case == 'first_after_wake':
            wake()
        if 'refused' in case:
            monkeypatch.setattr(m.fence, 'MAX_GRANTS', 0)
            monkeypatch.setattr(m.fence, 'MAX_CLEANUP_GRANTS', 0)
        if case.startswith('lost'):
            monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 1)

        release = m.OwnerPullReqMeta('release', 't', [], 'p', '', pull_tasks_count=1)
        pulls = {'release': release}
        if case.startswith('mixed'):
            pulls['write'] = m.OwnerPullReqMeta('write', 'xfer-seeded-missing', [[7]], 'p', '', pull_tasks_count=1)
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        with ctx, ctx.socket(zmq.ROUTER) as router:
            port = router.bind_to_random_port('tcp://127.0.0.1')
            receive = asyncio.create_task(m.fence.receive(d, f'tcp://127.0.0.1:{port}', pulls))

            async def drop(parts):
                assert msgspec.msgpack.decode(parts[1], type=m.fence.Reply).state == 'issued'

            async def process(op):
                peer, raw = await router.recv_multipart()
                cmd = msgspec.msgpack.decode(raw, type=m.fence.Command)
                assert cmd.operation == op
                if not cmd.release_retry and case == 'lost_open':
                    return cmd
                lose_reply = op == 'open' and not cmd.release_retry and case == 'lost_reply'
                sock = SimpleNamespace(send_multipart=drop) if lose_reply else router
                job = await p._grant_message(peer, sock, raw)
                if job:
                    await job
                return cmd

            try:
                first = await process('open')
                if case == 'first_after_wake':
                    await process('commit')
                    await receive
                    assert (p.get_finished()[0] or set()) == {'old'}
                    assert not p.reqs_need_send and not release.failed
                    return
                if split:
                    await process('commit')
                    monkeypatch.setattr(m, 'MAX_EARLY_RELEASES', 1)
                monkeypatch.setattr(m.fence, 'MAX_GRANTS', 8)
                wake()
                if case == 'refused_before_alloc':
                    p.reqs_need_send['t'].expire_time = 0
                    p._expire_sends()
                else:
                    await publish('new', 2)
                assert (p.get_finished()[0] or set()) == (set() if split else {'old'})
                retry = await process('open')
                assert first.release_id and retry.release_id == first.release_id
                assert not first.release_retry and retry.release_retry
                if case != 'lost_open':
                    await process('commit')
                await receive
                assert release.pull_tasks_count == 0 and release.failed == (case == 'lost_open')
                if case == 'refused_before_alloc':
                    await publish('new', 2)
                assert not (p.get_finished()[0] or set())
                assert p.reqs_need_send['t'].local_block_ids == [[2]]
                assert not p._grants.release_origins and not p._early_seeded_releases
            finally:
                receive.cancel()
                await asyncio.gather(receive, return_exceptions=True)
                del d.async_zmq_ctx

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize('timing', [
    'before_sleep', 'anonymous_waiter', 'anonymous_after_wake',
    'before_allocation', 'after_allocation', 'after_publish',
])
@pytest.mark.parametrize('mixed', [False, True])
def test_release_ticket_does_not_follow_reused_transfer_id(cpu_sender, timing, mixed):
    async def run():
        w = cpu_sender
        w._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        w.seen_base_addresses = []
        w._kv_unregistered = False
        early = timing in ('before_sleep', 'anonymous_waiter')
        requests = {'release': ('t', [])}
        if mixed:
            # For a live registration reject the write via the same-ID release.
            requests['write'] = ('t' if early or timing == 'anonymous_after_wake' else 'other', [[1]])
        raw = w._encoder.encode(m.core.MooncakeXferMetadata('host', 1, 1, 0, requests, [], [], []))
        ctx = zmq.asyncio.Context()
        with ctx, ctx.socket(zmq.ROUTER) as router, ctx.socket(zmq.DEALER) as peer:
            port = router.bind_to_random_port('tcp://127.0.0.1')
            peer.connect(f'tcp://127.0.0.1:{port}')

            async def exchange(op, ticket, data):
                await m.fence.send(peer, op, w.engine_id, ticket, data)
                identity, encoded = await router.recv_multipart()
                task = await w._grant_message(identity, router, encoded)
                if task:
                    await task
                return await m.fence.reply(peer)

            async def commit():
                frame = await exchange('commit', offer.ticket, raw)
                assert frame.state == 'result' and frame.ticket == offer.ticket
                response = msgspec.msgpack.decode(frame.result, type=m.core.MooncakeXferResponse)
                assert response.status == m.core.MooncakeXferResponseStatus.FINISH
                assert response.ok_reqs == ['release']
                assert (response.err_reqs or []) == (['write'] if mixed else [])

            if timing == 'after_publish':
                await record_sender_pages(w, t=[])
                await record_sender_pages(w, t=[[1]])
            if timing.startswith('anonymous'):
                meta = SimpleNamespace(req_blocks={'waiting': ('t', [[7]])})
                pending = SimpleNamespace(meta=meta, outstanding=w._reserve_payloads(meta), grant=None)
            if timing == 'anonymous_after_wake':
                w.unregister_kv_caches()
                w.restore_kv_caches()
            offer = await exchange('open', '' if mixed else m.fence.CLEANUP_OFFER, hashlib.sha256(raw).digest())
            assert offer.state == 'issued'
            if early:
                await commit()
            if timing != 'anonymous_after_wake':
                w.unregister_kv_caches()
                w.restore_kv_caches()
            if timing in ('before_allocation', 'anonymous_after_wake'):
                await commit()
            meta = m.core.MooncakeConnectorMetadata()
            meta.reqs_to_send['new'] = ('t', [])
            await w.record_send_reqs(meta)
            if timing.startswith('anonymous'):
                w._settle_payload(pending, 'waiting')
            if timing == 'after_publish':
                assert (w.get_finished()[0] or set()) == {'p-t'}
            if timing == 'after_allocation':
                await commit()
            meta.reqs_to_send['new'] = ('t', [[2]])
            await w.record_send_reqs(meta)
            if timing == 'after_publish':
                await commit()
            assert not (w.get_finished()[0] or set())
            assert w.reqs_need_send['t'].local_block_ids == [[2]]
            assert not w._grants.live and not w._registration.active
            assert w._classify_pull({'fresh': ('t', [])}, set()) == (['fresh'], [], [])
            assert (w.get_finished()[0] or set()) == {'new'}

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize('owns_memory,unregister_fails', [
    pytest.param(False, False, id='ack-only'),
    pytest.param(True, False, id='registered'),
    pytest.param(True, True, id='unregister-failed'),
])
def test_owner_grants_after_sleep_wake(cpu_sender, monkeypatch, owns_memory, unregister_fails):
    async def run():
        w = cpu_sender
        w.seen_base_addresses = [123] if owns_memory else []
        w._kv_data_lens = [4096] if owns_memory else []
        w._kv_unregistered = False
        w.engine = Mock()
        w.engine.initialize.return_value = 0
        w.transfer_backend = m.core.TransferEngineBackend(
            engine_cls=lambda: w.engine, hostname='127.0.0.1', protocol='tcp', device_name='')
        w.engine.batch_unregister_memory.return_value = 0
        w.engine.batch_register_memory.return_value = 0
        w._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        raw = w._encoder.encode(m.core.MooncakeXferMetadata(
            'host', 1, 1, 0, {'d': ('x', [[2]])}, [], [], []))
        frames = []

        async def reply(parts):
            frames.append(msgspec.msgpack.decode(parts[1], type=m.fence.Reply))

        async def message(op, ticket=''):
            data = raw if op == 'commit' else hashlib.sha256(raw).digest()
            cmd = m.fence.Command(op, w.engine_id, ticket, data)
            job = await w._grant_message(b'peer', SimpleNamespace(send_multipart=reply), w._encoder.encode(cmd))
            if job:
                await job
            return frames.pop()

        stale = [await message('open')]
        cancel_first = await message('open')
        if unregister_fails:
            prior = w._registration
            w.engine.batch_unregister_memory.side_effect = [1, 0]
            with pytest.raises(RuntimeError, match='unregistration failed'):
                w.unregister_kv_caches()
            assert not w._kv_unregistered
            stale.append(await message('open'))
            for _ in range(2):
                with pytest.raises(RuntimeError, match='unregistration failed'):
                    w.restore_kv_caches()
                assert w._registration is prior and not prior.acquire()
            w.engine.batch_register_memory.assert_not_called()
            blocked = await message('open')
            assert (await message('commit', blocked.ticket)).state == 'closed'

        w.unregister_kv_caches()
        w.unregister_kv_caches()
        assert w._kv_unregistered is owns_memory
        stale.append(await message('open'))
        w.restore_kv_caches()
        assert not w._kv_unregistered
        fresh = await message('open')
        assert (await message('cancel', cancel_first.ticket)).state == 'closed'
        assert (await message('commit', cancel_first.ticket)).state == 'closed'
        for offer in stale:
            assert offer.state == 'issued'
            # D can lose the first response and retry CANCEL until closed.
            assert (await message('commit', offer.ticket)).state == 'closed'
            assert (await message('cancel', offer.ticket)).state == 'closed'
            assert (await message('commit', offer.ticket)).state == 'closed'
        assert set(w._grants.live) == {fresh.ticket}

        # Exercise D's real cancellation loop after losing the COMMIT reply.
        async def send(encoded):
            await w._grant_message(b'peer', SimpleNamespace(send_multipart=reply), encoded)

        async def recv():
            return w._encoder.encode(frames.pop())

        socket = SimpleNamespace(send=send, recv=recv)
        monkeypatch.setattr(m.fence, 'dealer', lambda *_: nullcontext(socket))
        await asyncio.wait_for(m.fence.wait_closed(
            None, 'peer', w.engine_id, stale[0].ticket, lambda _: False), timeout=1)

        # D sends a nonempty table even to a PCP peer with no local regions.
        await record_sender_pages(w, x=[])
        await record_sender_pages(w, x=[[1]])
        current = w._registration
        w.restore_kv_caches()  # A redundant wake must not invalidate a live offer.
        assert w._registration is current
        result = await message('commit', fresh.ticket)
        assert result.state == 'result'
        response = msgspec.msgpack.decode(result.result, type=m.core.MooncakeXferResponse)
        assert response.ok_reqs == ['d'] and not response.err_reqs
        assert w.finished_sending_reqs == {'p-x'} and not w._grants.live
        assert w.engine.batch_register_memory.call_count == int(owns_memory)
        assert w.engine.batch_unregister_memory.call_count == int(owns_memory) + int(unregister_fails)

    asyncio.run(run())


@pytest.mark.parametrize('complete', [True, False])
def test_shutdown_stops_admission_before_draining_writes(cpu_sender, monkeypatch, complete):
    async def run():
        worker = cpu_sender
        worker.async_zmq_ctx = object()
        worker._sender_executor = Mock()
        worker.device_kv_caches = storage = object()
        registration = worker._registration
        assert registration.acquire()
        native = Mock()
        monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native)
        monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 5 if complete else 0)
        stop = asyncio.create_task(asyncio.to_thread(worker.shutdown))
        try:
            while registration.open and not stop.done():
                await asyncio.sleep(0.001)
            assert not registration.open
            assert not registration.acquire()
            native.assert_not_called()
            worker._sender_executor.shutdown.assert_not_called()
            if complete:
                assert not stop.done()
                registration.release()
                await stop
                native.assert_called_once()
                worker._sender_executor.shutdown.assert_called_once_with(wait=True)
            else:
                with pytest.raises(RuntimeError, match='not drained'):
                    await stop
                assert registration.active == 1 and worker.device_kv_caches is storage
                native.assert_not_called()
                worker._sender_executor.shutdown.assert_not_called()
                assert not registration.acquire()
        finally:
            if registration.active:
                registration.release()
            await asyncio.gather(stop, return_exceptions=True)
            del worker.async_zmq_ctx

    asyncio.run(asyncio.wait_for(run(), 10))


def test_failed_sleep_and_wake_preserve_grant_fence(cpu_sender):
    w = cpu_sender
    w.seen_base_addresses, w._kv_data_lens = [123], [4096]
    w._kv_unregistered = False
    w.engine = Mock()
    w.engine.initialize.return_value = 0
    w.transfer_backend = m.core.TransferEngineBackend(
        engine_cls=lambda: w.engine, hostname='127.0.0.1', protocol='tcp', device_name='')
    w.engine.batch_unregister_memory.return_value = 0
    w.engine.batch_register_memory.side_effect = [1, 0]

    prior = w._registration
    assert prior.acquire()
    with pytest.raises(RuntimeError, match='not drained'):
        w.unregister_kv_caches()
    w.restore_kv_caches()
    assert w._registration is prior and prior.active == 1
    w.engine.batch_unregister_memory.assert_not_called()
    prior.release()

    w.unregister_kv_caches()
    with pytest.raises(RuntimeError, match='registration failed'):
        w.restore_kv_caches()
    assert w._kv_unregistered and not w._registration.acquire()
    w.restore_kv_caches()
    assert not w._kv_unregistered and not prior.acquire()
    assert w._registration.acquire()
    w._registration.release()


@pytest.mark.parametrize('published', [False, True])
def test_unregister_exception_cannot_reopen_grants_after_shutdown(cpu_sender, published):
    w = cpu_sender
    w.seen_base_addresses, w._kv_data_lens = [123], [4096]
    w._kv_unregistered = False
    w.engine = Mock()
    w.engine.initialize.return_value = 0
    w.transfer_backend = m.core.TransferEngineBackend(
        engine_cls=lambda: w.engine, hostname='127.0.0.1', protocol='tcp', device_name='')
    w.engine.batch_unregister_memory.side_effect = [OSError('transport lost'), 0]

    async def fail_then_shutdown():
        if published:
            w.sender_loop = asyncio.get_running_loop()
            metadata = m.core.MooncakeConnectorMetadata()
            metadata.reqs_to_send['p'] = ('t', [])
            w._start_load_kv_async_fence(metadata, None)
            await asyncio.wrap_future(next(iter(w._tra170_publications)))
            assert not w._tra170_publications and 't' in w.reqs_need_send
        with pytest.raises(OSError, match='transport lost'):
            w.unregister_kv_caches()
        with pytest.raises(RuntimeError, match='unregistration failed'):
            w.restore_kv_caches()
        w.shutdown()

    asyncio.run(fail_then_shutdown())
    if published:
        assert not w.sender_loop.is_running()
        with pytest.raises(RuntimeError, match='sender loop stopped'):
            w._check_sender()
    w.unregister_kv_caches()
    w.unregister_kv_caches()
    assert w.engine.batch_unregister_memory.call_count == 2
    with pytest.raises(RuntimeError, match='without a valid KV cache registration'):
        w.restore_kv_caches()
    w.engine.batch_register_memory.assert_not_called()
    assert not w._registration.acquire()


def test_uncommitted_offer_expiry_is_final(monkeypatch):
    async def run():
        monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0)
        grants = m.fence.Grants()
        digest = hashlib.sha256(b'dst').digest()
        offer = grants.issue(digest, m.fence.Registration())
        await asyncio.sleep(.01)
        assert grants.cancel(offer.ticket).state == 'closed'
        assert grants.commit(offer.ticket, b'dst')[1].state == 'closed'
        assert not grants.live

    asyncio.run(run())


@pytest.mark.parametrize('mixed', [False, True], ids=['release-only', 'mixed'])
@pytest.mark.parametrize('fault', ['open_send', 'open_reply', 'open_silent', 'commit_send', 'commit_reply'])
def test_cleanup_retries_only_before_commit(monkeypatch, mixed, fault):
    async def run():
        worker = bare_worker()
        timeout = 1
        if fault == 'open_silent':
            timeout = 0.4
            monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', timeout)
        pull = m.OwnerPullReqMeta('release', 't', [], 'p', '', pull_tasks_count=1)
        pulls = {'release': pull}
        if mixed:
            pulls['data'] = m.OwnerPullReqMeta('data', 'x', [[2]], 'p', '', pull_tasks_count=1)
        worker._encoder = msgspec.msgpack.Encoder()
        worker._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        operations, commits, layouts = [], [], []

        def metadata(batch, *, include_layout):
            layouts.append(include_layout)
            return {req: meta.transfer_id for req, meta in batch.items()}

        async def send(sock, op, engine, ticket='', data=b'', **release):
            operations.append(op)
            if op == 'commit':
                commits.append(msgspec.msgpack.decode(data))
            if len(layouts) == 1 and fault == op + '_send':
                raise zmq.Again()

        async def reply(sock, ticket=None):
            if fault == 'open_silent' and operations == ['open']:
                # Only the first OPEN deadline can interrupt this wait in
                # time to back off and complete the retry within the budget.
                await asyncio.Event().wait()
            if len(layouts) == 1 and fault == operations[-1] + '_reply':
                raise zmq.Again()
            if operations[-1] == 'cancel':
                return m.fence.Reply('closed', ticket)
            if ticket is None:
                return m.fence.Reply('issued', f'ticket-{len(layouts)}')
            result = m.core.MooncakeXferResponse(m.core.MooncakeXferResponseStatus.FINISH, ok_reqs=['release'])
            return m.fence.Reply('result', ticket, worker._encoder.encode(result))

        worker._build_pull_metadata = metadata
        monkeypatch.setattr(m.fence, 'dealer', lambda *_: nullcontext(None))
        monkeypatch.setattr(m.fence, 'send', send)
        monkeypatch.setattr(m.fence, 'reply', reply)
        await asyncio.wait_for(m.fence.receive(worker, 'addr', pulls.copy()), timeout)
        if fault.startswith('open'):
            assert operations == ['open', 'open', 'commit']
            assert layouts == [mixed, False] and commits == [{'release': 't'}]
            assert not pull.failed
        else:
            # Once COMMIT starts, even a send error cannot prove non-delivery.
            assert operations == ['open', 'commit'] + (['cancel'] if mixed else [])
            assert layouts == [mixed] and len(commits) == 1
        assert pull.pull_tasks_count == 0
        if mixed:
            assert pulls['data'].pull_tasks_count == 0 and pulls['data'].failed
            assert worker._failed_recv_reqs.get_nowait() == 'data'
        assert worker.finished_recving_reqs == ({'data'} if mixed else set())
        assert worker._failed_recv_reqs.empty() and not worker._grant_recoveries
        worker._registration.close()

    asyncio.run(run())


def test_mixed_batch_admits_last_waiter_and_returns_its_slot_on_publication(cpu_sender, monkeypatch):
    from test_mooncake_layer_split import sender_queue

    async def run():
        w = cpu_sender
        monkeypatch.setattr(m, 'MAX_DEFERRED_PULLS', 2)
        monkeypatch.setattr(m, 'MAX_RESERVED_PULLS', 4)
        await record_sender_pages(w, ready=[])
        await record_sender_pages(w, ready=[[1]])
        async with sender_queue(w) as io:
            io.enqueue({'first': ('first', [[2]])})
            while 'first' not in w.reqs_need_send:
                await asyncio.sleep(0)
            io.enqueue({'ready': ('ready', [[2]]), 'second': ('second', [[2]])})
            assert (await io.next()).ok_reqs == ['ready']
            assert w._reserved_pull_count == 2
            # Hold all mover slots. Publication alone must return the wait slot.
            w._write_slots = asyncio.Semaphore(0)
            await record_sender_pages(w, second=[[1]])
            io.enqueue({'third': ('third', [[2]])})
            while 'third' not in w.reqs_need_send:
                await asyncio.sleep(0)
            io.enqueue({'overflow': ('overflow', [[2]])})
            assert (await io.next()).err_reqs == ['overflow']
            assert w._reserved_pull_count == 3
            await record_sender_pages(w, extra=[], excess=[])
            await record_sender_pages(w, extra=[[1]], excess=[[1]])
            io.enqueue({'extra': ('extra', [[2]]), 'excess': ('excess', [[2]])})
            assert (await io.next()).err_reqs == ['excess']
            while w._reserved_pull_count != 4:
                await asyncio.sleep(0)
            await record_sender_pages(w, first=[[1]], third=[[1]])
            w._write_slots.release()
            await io.join()
            results = [(await io.next()).ok_reqs for _ in range(4)]
            assert sorted(r for group in results for r in group) == ['extra', 'first', 'second', 'third']
            assert w._reserved_pull_count == 0

    asyncio.run(asyncio.wait_for(run(), 4))


@pytest.mark.parametrize('drop_results', [False, True])
def test_only_submitted_request_keeps_pages_after_uncertain_write(cpu_sender, monkeypatch, drop_results):
    from types import SimpleNamespace
    from test_mooncake_layer_split import wire_commit

    async def run():
        w = cpu_sender
        w.sender_loop = asyncio.get_running_loop()
        w._sender_executor = None
        w._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        await record_sender_pages(w, bad=[], writer=[], noop=[])
        # The real plugin rejects bad at projection. The backend emits no
        # descriptors for noop and exactly one for writer.
        await record_sender_pages(w, bad=[[1], [3]], writer=[[1]], noop=[[1]])
        # Exercise the vectorized planner itself. One real region, one
        # malformed source, and one empty destination for the no-op.
        def region(base):
            return SimpleNamespace(layer_name='layer', group_index=0,
                                   kv_block_len=8, block_len=8, base_addr=base)

        w._prepare_transfer_regions = lambda _: (
            [region(115)], m.PeerRegions([region(440)], 1), None)
        w._cache_page_count = lambda name: 4
        w._get_sender_transfer_plan = lambda **kwargs: (True, 0, 0, 8)
        w.kv_cache_config.transfer_groups = [SimpleNamespace(kv_cache_specs={'layer': None})]

        def fail_write(remote, src, dst, sizes):
            assert (src, dst, sizes) == ([123], [456], [8])
            return -1

        w._send_blocks = fail_write
        reqs = {r: (r, [[2]]) for r in ('bad', 'writer', 'noop', 'waiting')}
        reqs['noop'] = ('noop', [[]])
        meta = m.core.MooncakeXferMetadata('host', 1, 1, 0, reqs, [], [], [])
        encoded = wire_commit(w, meta)
        ticket = msgspec.msgpack.decode(encoded, type=m.fence.Command).ticket
        frames = []
        async def receive_reply(parts):
            frames.append(msgspec.msgpack.decode(parts[1], type=m.fence.Reply))

        try:
            job = await w._grant_message(b'peer', SimpleNamespace(send_multipart=receive_reply), encoded)
            await job
            assert w.reqs_need_send['bad'].sending == 0
            w._request_release(w.reqs_need_send['bad'])
            w._request_release(w.reqs_need_send['writer'])
            w.reqs_need_send['writer'].expire_time = 0
            w._expire_sends()
            assert (w.get_finished()[0] or set()) == {'p-bad', 'p-noop'}
            assert w.reqs_need_send['writer'].sending == w._reserved_pull_count == 1
            assert not w._waiting_for_publication
            # Shutdown cannot certify a failed write or discard its read pin.
            with monkeypatch.context() as deadline:
                deadline.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0)
                with pytest.raises(RuntimeError, match='not drained'):
                    await asyncio.to_thread(w.shutdown)
            assert not w._registration.open and w._registration.active == 1
            assert w._grants.live[ticket].writers == {'writer'}
            assert w.reqs_need_send['writer'].sending == w._reserved_pull_count == 1
            results = [msgspec.msgpack.decode(f.result, type=m.core.MooncakeXferResponse)
                       for f in frames if f.state == 'result']
            assert {r for response in results for r in response.err_reqs or []} >= {'bad'}
            assert {r for response in results for r in response.ok_reqs or []} == {'noop'}

            d = bare_worker()
            d._encoder = w._encoder
            d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
            d._build_pull_metadata = lambda *_a, **_kw: meta
            pulls = {r: m.OwnerPullReqMeta(r, r, [[2]], 'p', '', pull_tasks_count=1) for r in reqs}
            initial = [m.fence.Reply('issued', ticket)]
            if not drop_results:
                initial.extend(frames)
            checked = asyncio.Event()
            async def read_frame(_sock, _ticket=None):
                if initial:
                    return initial.pop(0)
                if drop_results and not asked:
                    raise zmq.Again()
                checked.set()
                return w._grants.cancel(ticket)
            asked = []
            async def send(_sock, op, *args, **kwargs):
                if op == 'cancel':
                    asked.append(op)
            monkeypatch.setattr(m.fence, 'dealer', lambda *_: nullcontext(None))
            monkeypatch.setattr(m.fence, 'send', send)
            monkeypatch.setattr(m.fence, 'reply', read_frame)
            task = asyncio.create_task(m.fence.receive(d, 'owner', pulls.copy()))
            try:
                await asyncio.wait_for(checked.wait(), 2)
                assert d.finished_recving_reqs == {'bad', 'noop', 'waiting'}
                assert pulls['bad'].failed and pulls['waiting'].failed
                assert pulls['noop'].failed == drop_results
                assert pulls['writer'].pull_tasks_count == 1
                assert not task.done()
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                for recovery in list(d._grant_recoveries):
                    recovery.cancel()
                await asyncio.gather(*d._grant_recoveries, return_exceptions=True)
                del d._registration
        finally:
            del w._registration

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('cleanup_slots', [0, 1])
def test_full_grant_table_retries_release_only_until_admitted(cpu_sender, monkeypatch, mixed, cleanup_slots):
    async def run():
        p, d = cpu_sender, bare_worker()
        monkeypatch.setattr(m.fence, 'MAX_GRANTS', 1)
        monkeypatch.setattr(m.fence, 'MAX_CLEANUP_GRANTS', cleanup_slots)
        full = p._grants.issue(hashlib.sha256(b'busy').digest(), p._registration).ticket
        p._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        await record_sender_pages(p, cleanup=[])
        await record_sender_pages(p, cleanup=[[1]])
        d._encoder = p._encoder
        d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        def metadata(pulls, *, include_layout):
            return m.core.MooncakeXferMetadata('host', 1, 1, 0,
                {r: (v.transfer_id, v.local_block_ids) for r, v in pulls.items()}, [], [], [])
        d._build_pull_metadata = metadata
        attempts, commits, jobs = [], [], []
        replies = asyncio.Queue()
        refused_twice = asyncio.Event()
        async def deliver(parts):
            frame = msgspec.msgpack.decode(parts[1], type=m.fence.Reply)
            if frame.state == 'refused' and len(attempts) == 2:
                refused_twice.set()
            await replies.put(frame)
        async def send(_sock, op, engine, ticket='', data=b'', **release):
            if op == 'open':
                attempts.append(data)
            elif op == 'commit':
                commits.append(p._xfer_meta_decoder.decode(data).req_blocks)
            raw = p._encoder.encode(m.fence.Command(op, engine, ticket, data, **release))
            job = await p._grant_message(b'peer', SimpleNamespace(send_multipart=deliver), raw)
            if job:
                jobs.append(job)
        async def reply(_sock, ticket=None):
            return await replies.get()
        monkeypatch.setattr(m.fence, 'dealer', lambda *_: nullcontext(None))
        monkeypatch.setattr(m.fence, 'send', send)
        monkeypatch.setattr(m.fence, 'reply', reply)
        pulls = {'release': m.OwnerPullReqMeta('release', 'cleanup', [], 'p', '', pull_tasks_count=1)}
        if mixed:
            pulls['data'] = m.OwnerPullReqMeta('data', 'other', [[2]], 'p', '', pull_tasks_count=1)
        job = asyncio.create_task(m.fence.receive(d, 'owner', pulls.copy()))
        try:
            if not cleanup_slots:
                await asyncio.wait_for(refused_twice.wait(), 1)
                assert not d._registration.active
                assert pulls['release'].pull_tasks_count == 1
                assert 'cleanup' in p.reqs_need_send and not commits
                p._grants.cancel(full)
            await job
            await asyncio.gather(*jobs)
            assert d.finished_recving_reqs == ({'data'} if mixed else set())
            if cleanup_slots:
                assert len(attempts) == (2 if mixed else 1)
                assert full in p._grants.live
                p._grants.cancel(full)
            assert commits == [{'release': ('cleanup', [])}]
            assert (p.get_finished()[0] or set()) == {'p-cleanup'}
            assert not pulls['release'].failed and pulls['release'].pull_tasks_count == 0
            assert not p._grants.live and not d._registration.active
        finally:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
    asyncio.run(asyncio.wait_for(run(), 4))


def test_cleanup_offer_cannot_submit_payload(cpu_sender):
    async def run():
        w = cpu_sender
        w._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        meta = m.core.MooncakeXferMetadata('host', 1, 1, 0, {'d': ('t', [[2]])}, [], [], [])
        raw = w._encoder.encode(meta)
        frames = []
        async def reply(parts):
            frames.append(msgspec.msgpack.decode(parts[1], type=m.fence.Reply))
        async def message(op, ticket, data):
            command = m.fence.Command(op, w.engine_id, ticket, data)
            return await w._grant_message(b'peer', SimpleNamespace(send_multipart=reply), w._encoder.encode(command))
        await message('open', m.fence.CLEANUP_OFFER, hashlib.sha256(raw).digest())
        ticket = frames.pop().ticket
        assert await message('commit', ticket, raw) is None
        assert frames.pop().state == 'closed'
        assert not w.reqs_need_send and not w._grants.live and not w._registration.active

    asyncio.run(run())


@pytest.mark.parametrize('scenario', [
    'intent_capacity', 'mixed_intent_capacity', 'unregister_before_offer',
    'unregister_before_commit', 'payload_unregister_before_offer',
    'retry_open_deadline', 'retry_commit_deadline', 'producer_reregisters_before_commit',
    'lost_first_open', 'lost_first_open_mixed',
])
def test_cleanup_when_intent_table_is_full_or_registration_closes(cpu_sender, monkeypatch, scenario):
    async def run():
        producer, consumer = cpu_sender, bare_worker()
        producer._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
        consumer._encoder = producer._encoder
        consumer._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        targets = []
        def metadata(pulls, *, include_layout):
            targets.append(include_layout)
            return m.core.MooncakeXferMetadata('host', 1, 1, 0,
                {r: (v.transfer_id, v.local_block_ids) for r, v in pulls.items()}, [], [], [])
        consumer._build_pull_metadata = metadata

        unregistered = []
        consumer._kv_unregistered = False
        consumer.seen_base_addresses = [123]

        def unregister(ptrs):
            unregistered.extend(ptrs)
            return 0

        consumer._kv_data_lens = [4096]
        consumer.transfer_backend = m.core.TransferEngineBackend(
            engine_cls=lambda: SimpleNamespace(initialize=lambda *_: 0, get_rpc_port=lambda: 1234,
                                               batch_unregister_memory=unregister),
            hostname='127.0.0.1', protocol='tcp', device_name='')
        mixed = scenario == 'mixed_intent_capacity'
        retry_deadline = scenario.startswith('retry_')
        full = scenario.endswith('intent_capacity') or retry_deadline
        payload_only = scenario == 'payload_unregister_before_offer'
        producer_reregisters = scenario == 'producer_reregisters_before_commit'
        if payload_only:
            monkeypatch.setattr(m.fence, 'MAX_GRANTS', 1)
        if retry_deadline:
            monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0.25)
        lost_open = scenario.startswith('lost_first_open')
        if lost_open:
            monkeypatch.setattr(m.fence.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 1)
        if full:
            monkeypatch.setattr(m, 'MAX_EARLY_RELEASES', 1)
            assert producer._remember_early_release('busy')

        blocked = asyncio.Event()
        resume = asyncio.Event()
        ctx = consumer.async_zmq_ctx = zmq.asyncio.Context()
        router = ctx.socket(zmq.ROUTER)
        endpoint = f'tcp://127.0.0.1:{router.bind_to_random_port("tcp://127.0.0.1")}'
        commands, jobs = [], []

        async def serve():
            while True:
                identity, raw = await router.recv_multipart()
                command = msgspec.msgpack.decode(raw, type=m.fence.Command)
                commands.append(command)
                if lost_open and len(commands) == 1:
                    assert command.operation == 'open'
                    continue  # Drop the handshake without raising a socket error on D.
                should_pause = (
                    (command.operation == 'open' and
                     ((full and len(commands) == 3 and scenario != 'retry_commit_deadline')
                      or (len(commands) == 1 and scenario.endswith('unregister_before_offer'))))
                    or (command.operation == 'commit' and
                        (scenario == 'unregister_before_commit' or (producer_reregisters and len(commands) == 2)
                         or (scenario == 'retry_commit_deadline' and len(commands) == 4)))
                )
                if should_pause:
                    blocked.set()
                    await resume.wait()
                job = await producer._grant_message(identity, router, raw)
                if job:
                    jobs.append(job)

        tid = 'xfer-seeded-cleanup'
        writes = []
        if producer_reregisters:
            await record_sender_pages(producer, **{tid: [], 'data': []})
            await record_sender_pages(producer, **{tid: [[1]], 'data': [[1]]})
            producer._write_ready = lambda *args: writes.append(args)
        pull = m.OwnerPullReqMeta('release', tid, [], 'p', '', pull_tasks_count=1)
        server = asyncio.create_task(serve())
        pulls = {} if payload_only else {'release': pull}
        if mixed or payload_only or producer_reregisters or scenario == 'lost_first_open_mixed':
            pulls['data'] = m.OwnerPullReqMeta('data', 'data', [[2]], 'p', '', pull_tasks_count=1)
        receive = asyncio.create_task(m.fence.receive(consumer, endpoint, pulls.copy()))
        try:
            if lost_open:
                await asyncio.wait_for(receive, 2)
                assert [cmd.operation for cmd in commands] == ['open', 'open', 'commit']
                assert producer._xfer_meta_decoder.decode(commands[-1].data).req_blocks == {'release': (tid, [])}
                if 'data' in pulls:
                    assert consumer._failed_recv_reqs.get_nowait() == 'data'
                    assert pulls['data'].pull_tasks_count == 0
                assert tid in producer._early_seeded_releases
                assert not pull.failed and pull.pull_tasks_count == 0
                await record_sender_pages(producer, **{tid: []})
                await record_sender_pages(producer, **{tid: [[1]]})
                assert (producer.get_finished()[0] or set()) == {'p-' + tid}
                assert tid not in producer.reqs_need_send
                return
            if producer_reregisters:
                await blocked.wait()
                producer._registration.close()
                producer._registration = m.fence.Registration()
                resume.set()
                await receive
                assert consumer._failed_recv_reqs.get_nowait() == 'data'
                assert pull.pull_tasks_count == 0 and not pull.failed
                assert 'data' in producer.reqs_need_send and not writes
                assert (producer.get_finished()[0] or set()) == {'p-' + tid}
                assert not (producer.get_finished()[0] or set())
                assert not producer._grants.live
                return
            if retry_deadline:
                await blocked.wait()
                done, _ = await asyncio.wait({receive}, timeout=0.4)
                assert receive in done, 'cleanup retry exceeded its deadline during socket I/O'
                await receive
                assert pull.failed and pull.pull_tasks_count == 0
                assert not consumer._registration.active and not consumer._grant_recoveries
                return
            if full:
                # Once the retry OPEN arrives, D has processed the COMMIT reply.
                while len(commands) < 3:
                    assert not receive.done(), 'D dropped the cleanup after COMMIT'
                    await asyncio.sleep(.005)
                await record_sender_pages(producer, busy=[])
                assert pull.pull_tasks_count == 1
                resume.set()
            else:
                await blocked.wait()
                consumer.unregister_kv_caches()
                assert unregistered == [123] and consumer._kv_unregistered
                if scenario == 'unregister_before_commit':
                    producer._registration.close()
                resume.set()

            if payload_only:
                await receive
                assert consumer._failed_recv_reqs.get_nowait() == 'data'
                with m.fence.dealer(consumer, endpoint) as peer:
                    digest = hashlib.sha256(b'next pull').digest()
                    await m.fence.send(peer, 'open', 'p', data=digest)
                    offer = await m.fence.reply(peer)
                    assert offer.state == 'issued', 'the abandoned OPEN still occupies a grant slot'
                    await m.fence.send(peer, 'cancel', 'p', offer.ticket)
                    assert (await m.fence.reply(peer, offer.ticket)).state == 'closed'
                assert [cmd.operation for cmd in commands] == ['open', 'cancel', 'open', 'cancel']
                return
            if mixed:
                while pull.pull_tasks_count:
                    await asyncio.sleep(.005)
                assert not receive.done() and pulls['data'].pull_tasks_count == 1
                producer.reqs_need_send['data'].ready.reject()

            await receive
            await asyncio.gather(*jobs)
            assert targets == ([True, False] if mixed else [False] * (2 if full else 1))
            assert pull.pull_tasks_count == 0 and not pull.failed
            assert tid in producer._early_seeded_releases
            commits = [producer._xfer_meta_decoder.decode(cmd.data).req_blocks
                       for cmd in commands if cmd.operation == 'commit']
            first = {'release': (tid, [])}
            if mixed:
                first['data'] = ('data', [[2]])
            assert commits == ([first, {'release': (tid, [])}] if full else [first])
            await record_sender_pages(producer, **{tid: []})
            assert tid not in producer._early_seeded_releases
            await record_sender_pages(producer, **{tid: [[1]]})
            assert (producer.get_finished()[0] or set()) == {'p-' + tid}
            assert tid not in producer.reqs_need_send
        finally:
            server.cancel()
            receive.cancel()
            await asyncio.gather(server, receive, *jobs, return_exceptions=True)
            router.close(0)
            del consumer.async_zmq_ctx
            ctx.term()

    asyncio.run(asyncio.wait_for(run(), 4))


def test_completed_pull_tables_are_reclaimed_while_sibling_write_is_unknown(monkeypatch):
    class BlockTable(list):
        pass

    class EncodedPull(bytearray):
        pass

    async def run():
        worker = bare_worker()
        worker._owner_peers = {'p': ['slow', 'fast']}
        worker._validate_destination_ids = lambda _: None
        worker._build_pull_metadata = lambda pulls, **_: list(pulls)
        worker._encoder = SimpleNamespace(encode=lambda value: EncodedPull(msgspec.msgpack.encode(value)))
        worker._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        pulls = {}
        completed_ids = [f'data-{i}' for i in range(128)]
        block_refs = {}
        for req in [*completed_ids, 'writer']:
            blocks = BlockTable([[2]])
            pulls[req] = m.OwnerPullReqMeta(req, req, blocks, 'p', '')
            block_refs[req] = weakref.ref(blocks)
        del blocks
        pending_cancel = asyncio.Event()
        close_writer = asyncio.Event()
        fast_done = asyncio.Event()
        encoded_refs, tasks = [], []
        read_count = {'slow': 0, 'fast': 0}

        async def track_receive(addr, pending):
            tasks.append(asyncio.current_task())
            await m.fence.receive(worker, addr, pending)
            if addr == 'fast':
                fast_done.set()

        async def send(addr, operation, engine, ticket='', data=b''):
            if operation == 'commit':
                encoded_refs.append(weakref.ref(data))
            if operation == 'cancel':
                pending_cancel.set()

        async def reply(addr, ticket=None):
            if ticket is None:
                return m.fence.Reply('issued', addr)
            read_count[addr] += 1
            status = m.core.MooncakeXferResponseStatus
            if addr == 'fast':
                result = m.core.MooncakeXferResponse(status.FINISH, ok_reqs=[*completed_ids, 'writer'])
            elif read_count[addr] == 1:
                result = m.core.MooncakeXferResponse(status.CONTINUE, ok_reqs=completed_ids)
            elif read_count[addr] == 2:
                return m.fence.Reply('unknown', ticket)
            else:
                await close_writer.wait()
                return m.fence.Reply('closed', ticket)
            return m.fence.Reply('result', ticket, msgspec.msgpack.encode(result))

        monkeypatch.setattr(m.fence, 'dealer', lambda _, addr: nullcontext(addr))
        monkeypatch.setattr(m.fence, 'send', send)
        monkeypatch.setattr(m.fence, 'reply', reply)
        worker.receive_kv_from_single_worker = track_receive
        worker.receive_kv('p', pulls)
        del pulls
        try:
            await pending_cancel.wait()
            await fast_done.wait()
            assert worker.finished_recving_reqs == set(completed_ids)
            assert worker._failed_recv_reqs.empty()
            with pytest.raises(RuntimeError, match='not drained'):
                worker._registration.close()
            gc.collect()
            assert all(block_refs[req]() is None for req in completed_ids)
            assert block_refs['writer']() is not None
            assert len(encoded_refs) == 2 and all(ref() is None for ref in encoded_refs)

            close_writer.set()
            await asyncio.gather(*tasks)
            assert worker.get_finished()[1] == {*completed_ids, 'writer'}
            assert worker._failed_recv_reqs.get_nowait() == 'writer'
            assert block_refs['writer']() is None
            worker._registration.close()
        finally:
            close_writer.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(asyncio.wait_for(run(), 4))


def test_stopped_sender_cannot_unregister_unconfirmed_writes(cpu_sender, monkeypatch):
    w = cpu_sender
    w._tra170_send_lock = asyncio.Lock()
    w.sender_loop = Mock()
    w.sender_loop.is_running.return_value = False
    w.engine = Mock()
    w.engine.initialize.return_value = 0
    w.transfer_backend = m.core.TransferEngineBackend(
        engine_cls=lambda: w.engine, hostname='127.0.0.1', protocol='tcp', device_name='')
    with pytest.raises(RuntimeError, match='sender loop stopped'):
        w.unregister_kv_caches()
    assert w._registration.acquire()
    with monkeypatch.context() as deadline:
        deadline.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0)
        with pytest.raises(RuntimeError, match='not drained'):
            w.shutdown()
    with pytest.raises(RuntimeError, match='sender loop stopped'):
        w.unregister_kv_caches()
    w._registration.release()
    w._tra170_publications = {Mock(): frozenset()}
    with pytest.raises(RuntimeError, match='sender loop stopped'):
        w.shutdown()
    assert not getattr(w, '_shutdown_complete', False)
    with pytest.raises(RuntimeError, match='sender loop stopped'):
        w.unregister_kv_caches()
    w._tra170_publications.clear()
    w._tra170_send_error = RuntimeError('unconfirmed')
    with pytest.raises(RuntimeError, match='sender failed'):
        w.unregister_kv_caches()
    w.engine.batch_unregister_memory.assert_not_called()
    w._tra170_send_error = None  # Allow the synthetic worker to be destroyed.
