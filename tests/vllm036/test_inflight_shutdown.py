# SPDX-License-Identifier: Apache-2.0
"""Cancel a live Mooncake write over loopback ZeroMQ during worker shutdown."""
import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
import zmq.asyncio

from hcu_vllm_das import mooncake_layer_split as m
from test_decoder_shutdown import owner
from test_mooncake_layer_split import bare_worker, record_sender_pages
from test_public_shutdown import make_connector


def test_cancel_unrecognized_ticket_returns_unknown():
    async def run():
        worker = bare_worker()
        worker._encoder = msgspec.msgpack.Encoder()
        command = m.fence.Command('cancel', worker.engine_id, 'other-epoch:1', b'')
        sock = Mock(send_multipart=AsyncMock())
        task = await worker._grant_message(b'peer', sock, worker._encoder.encode(command))
        assert task is None
        sock.send_multipart.assert_awaited_once()
        peer, data = sock.send_multipart.await_args.args[0]
        reply = msgspec.msgpack.decode(data, type=m.fence.Reply)
        assert peer == b'peer' and reply.ticket == command.ticket
        assert reply.state == 'unknown' and not reply.result

    asyncio.run(run())


@pytest.mark.parametrize('keep_serving, write_rc', [(True, 0), (False, 0), (True, -1)])
def test_shutdown_with_inflight_write(monkeypatch, keep_serving, write_rc):
    """D cancels during a write. P may stop listening as soon as its shutdown returns."""
    async def run():
        d = bare_worker()
        d.is_kv_consumer, d.is_kv_producer = True, False
        loop = d.receiver_loop = asyncio.get_running_loop()
        d._owner_peers = {'p': []}
        d._encoder = msgspec.msgpack.Encoder()
        d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        d._validate_destination_ids = lambda blocks: None
        d._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
            'localhost', 1, 1, 0,
            {r: (q.transfer_id, q.local_block_ids) for r, q in pulls.items()},
            [], [], [])
        native = Mock()
        monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native)
        monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 480)
        drain = d._registration.drain
        monkeypatch.setattr(d._registration, 'drain', lambda timeout: drain(min(timeout, 1.0)))
        started, cancelled, allow = asyncio.Event(), asyncio.Event(), asyncio.Event()
        resume_write = threading.Event()
        allow.set()
        frames, results = [], []
        reply = m.fence.reply

        async def observe(*args, **kwargs):
            frame = await reply(*args, **kwargs)
            frames.append((frame.state, len(frame.result)))
            return frame

        async def descriptors(ready, meta, *regions, descriptor_spans):
            descriptor_spans['D'] = slice(0, 1)
            return [101], [202], [8], [], None

        def write(*args):
            loop.call_soon_threadsafe(started.set)
            assert resume_write.wait(5)
            results.append(write_rc)
            return write_rc

        monkeypatch.setattr(m.fence, 'reply', observe)
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        stop = None
        try:
            async with owner(ctx, d, allow) as (p, commands):
                p._build_transfer_params = descriptors
                p._sender_executor = None
                p._send_blocks.side_effect = write
                await record_sender_pages(p, t=[[1]])
                cancel = p._grants.cancel

                def observe_cancel(ticket):
                    response = cancel(ticket)
                    cancelled.set()
                    return response

                monkeypatch.setattr(p._grants, 'cancel', observe_cancel)
                d.receive_kv('p', {'D': m.core.PullReqMeta('D', 't', [[2]], 'p', '')})
                await started.wait()
                stop = asyncio.create_task(asyncio.to_thread(make_connector(d).shutdown))
                await cancelled.wait()
                assert d._registration.active == 1 and not stop.done()
                assert p._registration.active and p.reqs_need_send['t'].sending == 1
                assert not d.finished_recving_reqs and d._failed_recv_reqs.empty()
                resume_write.set()
                if write_rc:
                    # A failed write does not prove the transport has drained.
                    # Both ends must keep the outstanding writer pinned.
                    try:
                        with pytest.raises(RuntimeError, match='not drained'):
                            await stop
                        assert results == [write_rc]
                        assert frames[1][0] == 'unknown' and frames[1][1] > 0
                        assert all(state != 'closed' for state, _ in frames)
                        assert p._registration.active == d._registration.active == 1
                        assert next(iter(p._grants.live.values())).writers == {'D'}
                        assert d._grant_recoveries and not d.finished_recving_reqs
                        assert d._failed_recv_reqs.empty() and d._invalid_block_ids.empty()
                        native.assert_not_called()
                    finally:
                        del p._registration
                    return
                await asyncio.to_thread(make_connector(p).shutdown)
                assert results == [0] and p._registration.active == 0
                assert not p._grants.live
                if keep_serving:
                    await stop
            # Outside owner(), the ROUTER is closed and no further polls can succeed.
            try:
                await stop
            except RuntimeError as exc:
                raise AssertionError(
                    f'{commands=}, {frames=}, {results=}, P active={p._registration.active}, '
                    f'D active={d._registration.active}, recoveries={len(d._grant_recoveries)}'
                ) from exc
            assert commands == ['open', 'commit', 'cancel']
            assert frames == [('issued', 0), ('closed', 0)]
            assert not d._registration.active and d.finished_recving_reqs == {'D'}
            native.assert_called_once()
        finally:
            resume_write.set()
            if stop is not None:
                await asyncio.gather(stop, return_exceptions=True)
            tasks = list(d._grant_recoveries)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            ctx.destroy(linger=0)
            del d.async_zmq_ctx
            # Test-only teardown prevents a second timeout in the fake worker's destructor.
            del d._registration

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(asyncio.wait_for(run(), 8))
