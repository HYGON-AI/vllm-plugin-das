"""Exercise destination-page reuse with the pinned scheduler and real ZMQ sockets."""
import asyncio
import ctypes
import hashlib
import threading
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
        grant.uncertain = True
        assert grants.finish(second, grant).state == 'unknown'
        assert grants.cancel(second).state == 'unknown'
        assert grants.issue(digest, registration).state == 'refused'

    asyncio.run(run())


@pytest.mark.parametrize('phase', ['queued', 'writing', 'cancel_receiver', 'lost_ack', 'ambiguous_error'])
def test_timeout_fences_actual_scheduler_page_reuse(cpu_sender, monkeypatch, phase):
    async def run():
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
        meta = m.core.PullReqMeta('old', 't', tables, 'p', '', pull_tasks_count=1)
        await record_sender_pages(producer, t=[])
        await record_sender_pages(producer, t=[[1]])
        producer.sender_loop = loop = asyncio.get_running_loop()
        producer._write_slots = asyncio.Semaphore(1)
        if phase == 'queued':
            await producer._write_slots.acquire()
        started, cancelled = asyncio.Event(), asyncio.Event()
        resume = threading.Event()
        copies = []

        async def descriptors(ready, metadata, *_):
            dst = metadata.req_blocks['old'][1][0][0]
            return [1], [dst], [1], [], None

        def write(_remote, _src, dst, _sizes):
            loop.call_soon_threadsafe(started.set)
            if phase in ('writing', 'cancel_receiver'):
                assert resume.wait(5)
            copies.append(dst[0])
            page[dst[0]] = 17
            return int(phase == 'ambiguous_error')

        producer._build_transfer_params = descriptors
        producer._send_blocks = write
        ctx = consumer.async_zmq_ctx = zmq.asyncio.Context()
        router = ctx.socket(zmq.ROUTER)
        port = router.bind_to_random_port('tcp://127.0.0.1')
        addr = f'tcp://127.0.0.1:{port}'
        commits = []
        jobs = []
        make_dealer = m.fence.dealer

        def dealer(worker, addr):
            sock = make_dealer(worker, addr)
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
                    cancelled.set()
                job = await producer._grant_message(identity, transport, raw)
                if job:
                    jobs.append(job)

        class Transport:
            async def send_multipart(self, parts):
                frame = msgspec.msgpack.decode(parts[1], type=m.fence.Reply)
                if phase != 'lost_ack' or frame.state != 'result':
                    await router.send_multipart(parts)

        transport = Transport()
        with ThreadPoolExecutor(1) as executor:
            producer._sender_executor = executor
            server = asyncio.create_task(serve())
            recv = asyncio.create_task(consumer.receive_kv_from_single_worker(addr, {'old': meta}))
            try:
                if phase != 'queued':
                    await started.wait()
                scheduler.finish_requests('old', RequestStatus.FINISHED_ABORTED)
                if phase == 'cancel_receiver':
                    recv.cancel()
                    await asyncio.gather(recv, return_exceptions=True)
                await cancelled.wait()
                assert manager.allocate_slots(new, 128) is None
                if phase in ('writing', 'cancel_receiver', 'ambiguous_error'):
                    assert not consumer.finished_recving_reqs and consumer._failed_recv_reqs.empty()
                    assert consumer._invalid_block_ids.empty()
                    with pytest.raises(RuntimeError, match='not drained'):
                        consumer._registration.close()
                if phase == 'ambiguous_error':
                    # A transport error does not prove remote DMA has drained.
                    assert not recv.done()
                    assert producer._grants.cancel(msgspec.msgpack.decode(
                        commits[0], type=m.fence.Command).ticket).state == 'unknown'
                    return
                resume.set()
                if phase == 'cancel_receiver':
                    await asyncio.gather(*consumer._grant_recoveries)
                else:
                    await recv
                assert consumer._failed_recv_reqs.get_nowait() == 'old'
                output = KVConnectorOutput(finished_recving=await consumer.fetch_finished_recving_reqs())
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
                assert copies == ([] if phase == 'queued' else [cell])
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
                if phase == 'ambiguous_error':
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
        pull = m.core.PullReqMeta('d', 'x', [[1]], 'p', '', pull_tasks_count=8)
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


def test_release_only_lost_reply_never_pins_destination_memory(monkeypatch):
    async def run():
        worker = bare_worker()
        pull = m.core.PullReqMeta('release', 't', [], 'p', '', pull_tasks_count=1)
        worker._encoder = msgspec.msgpack.Encoder()
        layouts = []

        def metadata(_, *, include_layout):
            layouts.append(include_layout)
            return []

        async def send(*args, **kwargs):
            pass

        async def reply(sock, ticket=None):
            if ticket:
                raise zmq.Again()
            return m.fence.Reply('issued', 'ticket')

        worker._build_pull_metadata = metadata
        monkeypatch.setattr(m.fence, 'dealer', lambda *_: nullcontext(None))
        monkeypatch.setattr(m.fence, 'send', send)
        monkeypatch.setattr(m.fence, 'reply', reply)
        await asyncio.wait_for(m.fence.receive(worker, 'addr', {'release': pull}), 1)
        assert layouts == [False] and pull.pull_tasks_count == 0
        assert not worker.finished_recving_reqs and worker._failed_recv_reqs.empty()
        assert not worker._grant_recoveries
        worker._registration.close()

    asyncio.run(run())
