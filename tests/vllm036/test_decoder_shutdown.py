# SPDX-License-Identifier: Apache-2.0
"""Decoder-only shutdown over loopback ZeroMQ with the real grant protocol."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import threading
from unittest.mock import Mock

import msgspec
import pytest
import zmq.asyncio

from hcu_vllm_das import mooncake_layer_split as m
from test_mooncake_layer_split import bare_worker, make_cpu_sender, record_sender_pages


@asynccontextmanager
async def owner(ctx, decoder, resume_cancel):
    p = make_cpu_sender()
    p.is_kv_producer = True
    p.sender_loop = asyncio.get_running_loop()
    p._send_blocks = Mock(return_value=0)
    p._xfer_meta_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferMetadata)
    p.sender_worker_queue = asyncio.Queue()
    await record_sender_pages(p, t=[])
    router = ctx.socket(zmq.ROUTER)
    port = router.bind_to_random_port('tcp://127.0.0.1')
    decoder._owner_peers['p'].append(f'tcp://127.0.0.1:{port}')
    commands = []

    async def serve():
        while True:
            identity, raw = await router.recv_multipart()
            operation = msgspec.msgpack.decode(raw, type=m.fence.Command).operation
            commands.append(operation)
            if operation == 'cancel':
                await resume_cancel.wait()
            await p.sender_worker_queue.put((identity, raw))

    server = asyncio.create_task(serve())
    sender = asyncio.create_task(p._sender_worker(router))
    try:
        yield p, commands
    finally:
        server.cancel()
        sender.cancel()
        await asyncio.gather(server, sender, return_exceptions=True)
        router.close(linger=0)


@pytest.mark.parametrize('scenario', ['unpublished', 'unresponsive', 'second_writer', 'both'])
def test_decoder_shutdown_cancels_unpublished_pull(monkeypatch, scenario):
    async def run():
        d = bare_worker()
        d.is_kv_consumer, d.is_kv_producer = True, False
        d.receiver_loop = loop = asyncio.get_running_loop()
        d._owner_peers = {'p': []}
        d._encoder = msgspec.msgpack.Encoder()
        d._xfer_resp_decoder = msgspec.msgpack.Decoder(m.core.MooncakeXferResponse)
        d._validate_destination_ids = lambda blocks: None
        d._build_pull_metadata = lambda pulls, include_layout: m.core.MooncakeXferMetadata(
            'localhost', 1, 1, 0,
            {r: (q.transfer_id, q.local_block_ids) for r, q in pulls.items()},
            [], [], [])
        meta = m.core.PullReqMeta('D', 't', [[2]], 'p', '')
        native_shutdown = Mock()
        monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native_shutdown)
        monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 480)
        registration = d._registration
        drain = registration.drain
        deadline = 0.3 if scenario == 'unresponsive' else 2.0
        monkeypatch.setattr(registration, 'drain', lambda timeout: drain(min(timeout, deadline)))
        ctx = d.async_zmq_ctx = zmq.asyncio.Context()
        resume_cancel = asyncio.Event()
        if scenario != 'unresponsive':
            resume_cancel.set()
        started, resume_write = asyncio.Event(), threading.Event()

        async def descriptors(ready, meta, *regions, descriptor_spans):
            descriptor_spans['D'] = slice(0, 1)
            return [101], [202], [8], [], None

        def write(*args):
            loop.call_soon_threadsafe(started.set)
            assert resume_write.wait(5)
            return 0

        async with AsyncExitStack() as stack:
            stack.callback(delattr, d, 'async_zmq_ctx')
            stack.callback(ctx.destroy, linger=0)
            p, commands = await stack.enter_async_context(owner(ctx, d, resume_cancel))
            if scenario == 'second_writer':
                writer, writes = await stack.enter_async_context(owner(ctx, d, resume_cancel))
                writer._build_transfer_params = descriptors
                writer._sender_executor = None
                writer._send_blocks.side_effect = write
                await record_sender_pages(writer, t=[[1]])
            try:
                d.receive_kv('p', {'D': meta})
                while not p._waiting_for_publication:
                    await asyncio.sleep(0.001)
                if scenario == 'second_writer':
                    await started.wait()
                assert commands == ['open', 'commit']
                assert p._registration.active == 1
                assert registration.active == len(d._owner_peers['p'])
                if scenario == 'unresponsive':
                    # A missed deadline must leave the recovery running. Retrying
                    # shutdown must not cancel it or certify any destination page.
                    for _ in range(2):
                        with pytest.raises(RuntimeError, match='not drained'):
                            await asyncio.to_thread(d.shutdown)
                        assert registration.active == 1 and not registration.open
                        assert not registration.receivers and len(d._grant_recoveries) == 1
                        assert not d.finished_recving_reqs and d._invalid_block_ids.empty()
                        native_shutdown.assert_not_called()
                    assert 'cancel' in commands
                    deadline = 2.0
                    resume_cancel.set()
                stop = asyncio.create_task(asyncio.to_thread(d.shutdown))
                if scenario == 'second_writer':
                    while registration.active != 1 or 'cancel' not in writes:
                        await asyncio.sleep(0.001)
                    assert not stop.done() and not p._registration.active
                    assert writer._registration.active and meta.pull_tasks_count == 1
                    assert not d.finished_recving_reqs and d._invalid_block_ids.empty()
                    assert d._failed_recv_reqs.empty()
                    native_shutdown.assert_not_called()
                    resume_write.set()
                if scenario == 'both':
                    # Either P's rejection or D's cancellation can win the race.
                    await asyncio.gather(stop, asyncio.to_thread(p.shutdown))
                else:
                    await stop
                    assert 'cancel' in commands
                await asyncio.to_thread(d.shutdown)
                assert not registration.open and not registration.active
                assert not registration.pull_errors
                assert not registration.receivers
                assert p._registration.open == (scenario != 'both')
                assert not p._registration.active
                assert not p._waiting_for_publication and not p._reserved_pull_count
                assert d.finished_recving_reqs == {'D'} and meta.failed
                assert d._failed_recv_reqs.get_nowait() == 'D' and d._failed_recv_reqs.empty()
                p._send_blocks.assert_not_called()
                if scenario == 'second_writer':
                    writer._send_blocks.assert_called_once()
                    assert not writer._registration.active
                native_shutdown.assert_called_once()
            finally:
                resume_cancel.set()
                resume_write.set()
                for task in list(d._grant_recoveries):
                    task.cancel()
                await asyncio.gather(*d._grant_recoveries, return_exceptions=True)

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(asyncio.wait_for(run(), 8))
