# SPDX-License-Identifier: Apache-2.0
"""Closing the owner must not strand a cancelling decoder."""
import asyncio
from unittest.mock import Mock

import msgspec
import pytest
import zmq.asyncio

from hcu_vllm_das import mooncake_layer_split as m
from test_decoder_shutdown import owner
from test_mooncake_layer_split import bare_worker


@pytest.mark.parametrize('pause_reply', [False, True])
def test_decoder_can_finish_when_owner_closes_after_cancel(monkeypatch, pause_reply):
    """P closes its ROUTER as soon as local shutdown completes."""
    from concurrent.futures import Future
    import threading

    async def run():
        d = bare_worker()
        d.is_kv_consumer, d.is_kv_producer = True, False
        d.receiver_loop = asyncio.get_running_loop()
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
        received = asyncio.Event()
        sending, resume = asyncio.Event(), asyncio.Event()
        if pause_reply:
            send = zmq.asyncio.Socket.send_multipart

            async def hold_closed(sock, parts, *args, **kwargs):
                if len(parts) == 2 and msgspec.msgpack.decode(parts[1], type=m.fence.Reply).state == 'closed':
                    sending.set()
                    await resume.wait()
                return await send(sock, parts, *args, **kwargs)

            monkeypatch.setattr(zmq.asyncio.Socket, 'send_multipart', hold_closed)
        reply = m.fence.reply
        frames = []

        async def observe(*args, **kwargs):
            frame = await reply(*args, **kwargs)
            frames.append(frame.state)
            if frame.state in ('pending', 'closed'):
                received.set()
            return frame

        monkeypatch.setattr(m.fence, 'reply', observe)
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        allow = asyncio.Event()
        allow.set()
        # Runner.close() joins default executor threads even after wait_for
        # cancels the test. Keep a stuck decoder outside that executor.
        shutdown = Future()

        def stop_decoder():
            try:
                shutdown.set_result(d.shutdown())
            except BaseException as exc:
                shutdown.set_exception(exc)

        stop = None
        try:
            async with owner(ctx, d, allow) as (p, commands):
                d.receive_kv('p', {'D': m.core.PullReqMeta('D', 't', [[2]], 'p', '')})
                while not p._waiting_for_publication:
                    await asyncio.sleep(0.001)
                stop = asyncio.wrap_future(shutdown)
                threading.Thread(target=stop_decoder, daemon=True).start()
                if pause_reply:
                    await sending.wait()
                    try:
                        assert not p._grants.live
                        assert p._registration.stop_admission() == 1
                        with pytest.raises(RuntimeError, match='not drained'):
                            p._registration.drain(0)
                    finally:
                        resume.set()
                await received.wait()
                assert commands == ['open', 'commit', 'cancel']
                assert frames == ['issued', 'closed']
                await asyncio.to_thread(p.shutdown)
                assert p._registration.active == 0
                p._send_blocks.assert_not_called()
            # The peer no longer serves requests after its own shutdown.
            try:
                await asyncio.wait_for(asyncio.shield(stop), timeout=1.5)
            except RuntimeError as exc:
                raise AssertionError(
                    f'{commands=}, {frames=}, D active={d._registration.active}, '
                    f'recoveries={len(d._grant_recoveries)}'
                ) from exc
            assert d._registration.active == 0
            native.assert_called_once()
        finally:
            resume.set()
            if stop is not None:
                # An outer timeout already exhausted the test's budget.
                await asyncio.wait({stop}, timeout=0 if asyncio.current_task().cancelling() else 1.5)
                if stop.done():
                    stop.exception()  # Consume a secondary failure during cleanup.
            recovery = list(d._grant_recoveries)
            for task in recovery:
                task.cancel()
            await asyncio.gather(*recovery, return_exceptions=True)
            ctx.destroy(linger=0)
            del d.async_zmq_ctx
            # A failed scenario has a synthetic outstanding grant. Prevent
            # the Core destructor from repeating the real 90-second wait.
            active = d._registration.active
            del d._registration
            assert stop is None or stop.done(), (
                f'D shutdown stalled: {commands=}, {frames=}, D active={active}, '
                f'recoveries={len(recovery)}')

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(asyncio.wait_for(run(), 6))
