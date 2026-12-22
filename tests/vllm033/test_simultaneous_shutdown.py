# SPDX-License-Identifier: Apache-2.0
"""Exercise simultaneous Layer Split shutdown over loopback ZeroMQ."""
import asyncio
from contextlib import nullcontext
from unittest.mock import Mock

import msgspec
import pytest
import zmq.asyncio

from hcu_vllm_das import mooncake_layer_split as m
from test_decoder_shutdown import owner
from test_mooncake_layer_split import bare_worker
from test_public_shutdown import make_connector


@pytest.mark.parametrize("mode", ["keep_serving", "close_immediately", "finish_first"])
def test_simultaneous_shutdown(monkeypatch, mode):
    """Race two public shutdown calls while P is waiting for KV publication.

    keep_serving is the control. close_immediately uses normal loopback timing.
    finish_first defers dispatch of cancel until after P has finished its pull.
    """
    async def run():
        d = bare_worker()
        d.is_kv_consumer, d.is_kv_producer = True, False
        d.receiver_loop = asyncio.get_running_loop()
        d._owner_peers = {"p": []}
        d._encoder = msgspec.msgpack.Encoder()
        d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        d._validate_destination_ids = lambda blocks: None
        d._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
            "localhost", 1, 1, 0,
            {r: (q.transfer_id, q.local_block_ids) for r, q in pulls.items()},
            [], [], [])
        native = Mock()
        monkeypatch.setattr(m.core.MooncakeConnectorWorker, "shutdown", native)
        monkeypatch.setattr(m.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 480)
        drain = d._registration.drain
        monkeypatch.setattr(d._registration, "drain", lambda timeout: drain(min(timeout, 1.0)))
        dispatch_cancel, sent_cancel = asyncio.Event(), asyncio.Event()
        if mode != "finish_first":
            dispatch_cancel.set()

        events = []
        send, reply = m.fence.send, m.fence.reply
        send_parts = zmq.asyncio.Socket.send_multipart

        async def trace_send(sock, operation, *args, **kwargs):
            await send(sock, operation, *args, **kwargs)
            events.append(f"D queued {operation}")
            if operation == "cancel":
                sent_cancel.set()

        async def trace_reply(*args, **kwargs):
            frame = await reply(*args, **kwargs)
            events.append(f"D received {frame.state}")
            return frame

        async def trace_parts(sock, parts, *args, **kwargs):
            frame = msgspec.msgpack.decode(parts[1], type=m.fence.Reply)
            tag = frame.state
            if tag == "result":
                tag = d._xfer_resp_decoder.decode(frame.result).status.name
            result = await send_parts(sock, parts, *args, **kwargs)
            events.append(f"P queued {tag}")
            return result

        monkeypatch.setattr(m.fence, "send", trace_send)
        monkeypatch.setattr(m.fence, "reply", trace_reply)
        monkeypatch.setattr(zmq.asyncio.Socket, "send_multipart", trace_parts)
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        stop_d = None
        try:
            async with owner(ctx, d, dispatch_cancel) as (p, commands):
                meta = m.core.PullReqMeta("D", "t", [[2]], "p", "")
                d.receive_kv("p", {"D": meta})
                while not p._waiting_for_publication:
                    await asyncio.sleep(0.001)
                assert p._registration.active == d._registration.active == 1
                stop_d = asyncio.create_task(asyncio.to_thread(make_connector(d).shutdown))
                if mode == "finish_first":
                    await asyncio.wait_for(sent_cancel.wait(), 0.8)
                stop_p = asyncio.create_task(asyncio.to_thread(make_connector(p).shutdown))
                await stop_p
                assert not p._registration.active and not p._grants.live
                p._send_blocks.assert_not_called()
                if mode == "keep_serving":
                    await stop_d
            # owner() closes the ROUTER at the end of P's local shutdown.
            events.append("ROUTER closed")
            try:
                await stop_d
            except RuntimeError as exc:
                raise AssertionError(
                    f"{mode=}, {commands=}, {events=}, D active={d._registration.active}, "
                    f"recoveries={len(d._grant_recoveries)}"
                ) from exc
            assert not d._registration.active and d.finished_recving_reqs == {"D"}
            if mode == "finish_first":
                assert "D received result" in events
            assert d._failed_recv_reqs.get_nowait() == "D" and d._failed_recv_reqs.empty()
            assert meta.failed
            native.assert_called_once()
        finally:
            dispatch_cancel.set()
            if stop_d is not None:
                await asyncio.gather(stop_d, return_exceptions=True)
            recoveries = list(d._grant_recoveries)
            for task in recoveries:
                task.cancel()
            await asyncio.gather(*recoveries, return_exceptions=True)
            ctx.destroy(linger=0)
            del d.async_zmq_ctx
            # Avoid making the test double's destructor repeat a failed drain.
            del d._registration

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(asyncio.wait_for(run(), 8))



@pytest.mark.parametrize('last', [
    'finish', 'closed', 'wrong_ticket', 'duplicate', 'incomplete', 'lost',
    'notice_closed', 'notice_timeout', 'notice_wrong_ticket', 'notice_writers', 'notice_unknown',
    'notice_partial',
])
def test_cancel_after_partial_result(monkeypatch, last):
    """Retire confirmed pages once and keep unresolved writes pinned on errors."""
    async def run():
        worker = bare_worker()
        worker._encoder = msgspec.msgpack.Encoder()
        worker._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        worker._build_pull_metadata = lambda *args, **kwargs: ['layout']
        pulls = {r: m.core.PullReqMeta(r, r, [[1]], 'p', '', pull_tasks_count=1)
                 for r in ('a', 'b', 'c')}
        reading, retry, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        frames = asyncio.Queue()
        commands = []
        status = m.core.MooncakeXferResponseStatus

        def result(code, ids, ticket='t'):
            msg = m.core.MooncakeXferResponse(code, ok_reqs=ids)
            return m.fence.Reply('result', ticket, worker._encoder.encode(msg))

        async def send(raw):
            cmd = msgspec.msgpack.decode(raw, type=m.fence.Command)
            commands.append(cmd.operation)
            if cmd.operation == 'open':
                frames.put_nowait(m.fence.Reply('issued', 't'))
            elif cmd.operation == 'cancel':
                assert cmd.ticket == 't'
                frames.put_nowait(result(status.CONTINUE, ['a']))
                if last.startswith('notice_'):
                    frames.put_nowait(m.fence.Reply('unknown', 't'))
                    if last == 'notice_timeout':
                        return
                frames.put_nowait({
                    'notice_partial': result(status.CONTINUE, ['b']),
                    'notice_closed': m.fence.Reply('closed', 't'),
                    'notice_wrong_ticket': m.fence.Reply('closed', 'other'),
                    'notice_writers': m.fence.Reply('unknown', 't', msgspec.msgpack.encode(['c'])),
                    'notice_unknown': m.fence.Reply('unknown', 't'),
                    'finish': result(status.FINISH, ['b', 'c']),
                    'closed': m.fence.Reply('closed', 't'),
                    'wrong_ticket': result(status.FINISH, ['b', 'c'], 'other'),
                    'duplicate': result(status.FINISH, ['b', 'b']),
                    'incomplete': result(status.FINISH, ['b']),
                    'lost': None,
                }[last])

        async def recv():
            if commands[-1] == 'commit':
                reading.set()
            frame = await frames.get()
            if frame is None:
                raise zmq.Again()
            return worker._encoder.encode(frame)

        async def wait_closed(*args):
            retry.set()
            await release.wait()

        sock = Mock(send=send, recv=recv)
        dealer = Mock(return_value=nullcontext(sock))
        monkeypatch.setattr(m.fence, 'dealer', dealer)
        monkeypatch.setattr(m.fence, 'wait_closed', wait_closed)
        receiver = asyncio.create_task(m.fence.receive(worker, 'peer', pulls))
        try:
            await reading.wait()
            receiver.cancel()
            with pytest.raises(asyncio.CancelledError):
                await receiver
            needs_retry = last not in ('finish', 'closed', 'notice_closed')
            successful = {'a', 'b'} if last == 'notice_partial' else {'a'}
            failed = set()
            if needs_retry:
                await retry.wait()
                if last == 'notice_writers':
                    failed.add(worker._failed_recv_reqs.get_nowait())
                    assert failed == {'b'}
                assert worker.finished_recving_reqs == successful | failed
                assert worker._registration.active == 1
                assert set(pulls) == {'a', 'b', 'c'} - successful - failed
                assert worker._failed_recv_reqs.empty()
                release.set()
            await asyncio.gather(*worker._grant_recoveries)
            dealer.assert_called_once()
            assert commands == ['open', 'commit', 'cancel']
            assert retry.is_set() == needs_retry
            assert worker._registration.active == 0 and not pulls
            assert worker.finished_recving_reqs == {'a', 'b', 'c'}
            if last != 'finish':
                expected = {'a', 'b', 'c'} - successful
                for _ in expected - failed:
                    failed.add(worker._failed_recv_reqs.get_nowait())
                assert failed == expected
            assert worker._failed_recv_reqs.empty()
        finally:
            release.set()
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            for task in list(worker._grant_recoveries):
                task.cancel()
            await asyncio.gather(*worker._grant_recoveries, return_exceptions=True)
            del worker._registration

    asyncio.run(asyncio.wait_for(run(), 3))
