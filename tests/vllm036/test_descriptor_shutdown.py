# SPDX-License-Identifier: Apache-2.0
"""Exercise a descriptor failure racing with shutdown over loopback ZeroMQ."""
import asyncio
from unittest.mock import Mock

import msgspec
import pytest
import zmq.asyncio

from hcu_vllm_das import mooncake_layer_split as m
from test_decoder_shutdown import owner
from test_mooncake_layer_split import bare_worker, record_sender_pages
from test_public_shutdown import make_connector


@pytest.mark.parametrize("keep_serving", [False, True])
def test_cancel_after_descriptor_error(monkeypatch, keep_serving):
    """A queued 'closed' must survive an earlier 'unknown' on the same connection."""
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
        preparing, fail, dispatch = asyncio.Event(), asyncio.Event(), asyncio.Event()
        received, resume, replied = asyncio.Event(), asyncio.Event(), asyncio.Event()
        sent, observed = [], []
        reply, send_parts = m.fence.reply, zmq.asyncio.Socket.send_multipart
        original_socket = None

        async def descriptors(*args, **kwargs):
            preparing.set()
            await fail.wait()
            raise ValueError("injected descriptor failure")

        async def watch_reply(sock, ticket=None):
            nonlocal original_socket
            frame = await reply(sock, ticket)
            observed.append(frame.state)
            if frame.state == "unknown" and not frame.result and not received.is_set():
                original_socket = sock
                received.set()
                # Let the sender process the already queued cancel while the
                # receiver is descheduled. Neither remove nor inject any frame.
                await resume.wait()
            return frame

        async def watch_send(sock, parts, *args, **kwargs):
            frame = msgspec.msgpack.decode(parts[1], type=m.fence.Reply)
            result = await send_parts(sock, parts, *args, **kwargs)
            sent.append((parts[0], frame.ticket, frame.state))
            if frame.state == "closed":
                replied.set()
            return result

        monkeypatch.setattr(m.fence, "reply", watch_reply)
        monkeypatch.setattr(zmq.asyncio.Socket, "send_multipart", watch_send)
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        stop_d = None
        try:
            async with owner(ctx, d, dispatch) as (p, commands):
                p._build_transfer_params = descriptors
                await record_sender_pages(p, t=[[1]])
                meta = m.core.PullReqMeta("D", "t", [[2]], "p", "")
                d.receive_kv("p", {"D": meta})
                await preparing.wait()
                stop_d = asyncio.create_task(asyncio.to_thread(make_connector(d).shutdown))
                while "cancel" not in commands:
                    await asyncio.sleep(0.001)
                fail.set()
                await received.wait()
                dispatch.set()
                await replied.wait()
                assert [state for _, _, state in sent] == ["issued", "unknown", "closed"]
                assert len({(peer, ticket) for peer, ticket, _ in sent}) == 1
                assert await original_socket.poll(timeout=500, flags=zmq.POLLIN)
                assert commands == ["open", "commit", "cancel"]
                assert not d.finished_recving_reqs and d._registration.active == 1
                await asyncio.to_thread(make_connector(p).shutdown)
                assert not p._registration.active and not p._grants.live
                p._send_blocks.assert_not_called()
                if keep_serving:
                    resume.set()
                    await stop_d
            # P has now stopped listening. D already has the confirmation in its queue.
            resume.set()
            try:
                await stop_d
            except RuntimeError as exc:
                raise AssertionError(
                    f"{commands=}, P sent={[f[2] for f in sent]}, D read={observed}, "
                    f"D active={d._registration.active}, recoveries={len(d._grant_recoveries)}"
                ) from exc
            assert commands == ["open", "commit", "cancel"]
            assert observed == ["issued", "unknown", "closed"]
            assert not d._registration.active and meta.failed
            assert d.finished_recving_reqs == {"D"}
            assert d._failed_recv_reqs.get_nowait() == "D" and d._failed_recv_reqs.empty()
            native.assert_called_once()
        finally:
            fail.set()
            dispatch.set()
            resume.set()
            if stop_d is not None:
                await asyncio.gather(stop_d, return_exceptions=True)
            tasks = list(d._grant_recoveries)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            ctx.destroy(linger=0)
            del d.async_zmq_ctx
            del d._registration

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(asyncio.wait_for(run(), 8))
