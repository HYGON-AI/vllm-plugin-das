# SPDX-License-Identifier: Apache-2.0
"""Producer shutdown with committed pulls and no further KV publication."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import threading
from unittest.mock import Mock

import pytest

from hcu_vllm_das import mooncake_layer_split as m
from test_mooncake_layer_split import cpu_sender, record_sender_pages, sender_queue


@pytest.fixture
def producer(cpu_sender, monkeypatch):
    worker = cpu_sender
    worker.is_kv_producer = True
    worker.async_zmq_ctx = object()
    worker._send_blocks = Mock(return_value=0)
    native_shutdown = Mock()
    monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native_shutdown)
    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 480)
    # Shorten only the teardown deadline, never the publication timeout.
    drain = worker._registration.drain
    monkeypatch.setattr(worker._registration, 'drain', lambda timeout: drain(min(timeout, 1.0)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker._sender_executor = Mock(wraps=pool)
        try:
            yield worker, native_shutdown
        finally:
            del worker.async_zmq_ctx


@pytest.mark.parametrize('late_dispatch', [False, True])
def test_shutdown_retires_unpublished_pull_without_dma(producer, late_dispatch):
    async def run():
        worker, native_shutdown = producer
        worker.sender_loop = asyncio.get_running_loop()
        registration = worker._registration
        entered, resume = asyncio.Event(), asyncio.Event()
        if late_dispatch:
            dispatch = worker._dispatch_pull
            wake = worker._stop_pending_pulls

            def wake_before_dispatch(registration):
                wake(registration)
                resume.set()

            worker._stop_pending_pulls = wake_before_dispatch

            async def delayed(*args):
                entered.set()
                await asyncio.wait_for(resume.wait(), 3)
                await dispatch(*args)

            worker._dispatch_pull = delayed

        await record_sender_pages(worker, pending=[])
        async with sender_queue(worker) as io:
            io.enqueue({'D': ('pending', [[2]])})
            if late_dispatch:
                await entered.wait()
            else:
                while not worker._waiting_for_publication:
                    await asyncio.sleep(0)
            assert registration.active == 1
            assert worker.reqs_need_send['pending'].sending == 0
            await asyncio.to_thread(worker.shutdown)
            await io.join()
            result = await io.next()
            assert result.status == m.core.MooncakeXferResponseStatus.FINISH
            assert result.err_reqs == ['D'] and not result.ok_reqs
            assert not registration.open and registration.active == 0
            assert not worker._waiting_for_publication and not worker._grants.live
            assert worker._reserved_pull_count == 0
            assert not worker.reqs_need_send['pending'].hcu_pull_pending
            worker._send_blocks.assert_not_called()
            native_shutdown.assert_called_once()
            worker._sender_executor.shutdown.assert_called_once_with(wait=True)

    asyncio.run(asyncio.wait_for(run(), 5))


def test_shutdown_waits_for_submitted_write_but_not_its_unpublished_sibling(producer):
    async def run():
        worker, native_shutdown = producer
        worker.sender_loop = loop = asyncio.get_running_loop()
        started, resume = asyncio.Event(), threading.Event()

        async def descriptors(ready, meta, *regions, descriptor_spans):
            assert [req for req, _ in ready] == ['A']
            descriptor_spans['A'] = slice(0, 1)
            return [101], [202], [8], [], None

        def write(*args):
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(4)
            return 0

        worker._build_transfer_params = descriptors
        worker._send_blocks.side_effect = write
        await record_sender_pages(worker, writer=[], pending=[])
        await record_sender_pages(worker, writer=[[1]])
        async with sender_queue(worker) as io:
            io.enqueue({'A': ('writer', [[2]]), 'B': ('pending', [[3]])})
            await started.wait()
            stop = asyncio.create_task(asyncio.to_thread(worker.shutdown))
            try:
                while worker._waiting_for_publication and not stop.done():
                    await asyncio.sleep(0.001)
                assert not worker._waiting_for_publication
                assert not worker._registration.acquire()
                assert worker._registration.active == 1 and not stop.done()
                assert worker.reqs_need_send['writer'].sending == 1
                native_shutdown.assert_not_called()
                worker._sender_executor.shutdown.assert_not_called()
            finally:
                resume.set()
                await stop
            await io.join()
            assert (await io.next()).ok_reqs == ['A']
            assert (await io.next()).err_reqs == ['B']
            assert not worker._registration.active and not worker._grants.live
            assert worker._reserved_pull_count == 0
            worker._send_blocks.assert_called_once_with('localhost:1', [101], [202], [8])
            native_shutdown.assert_called_once()
            worker._sender_executor.shutdown.assert_called_once_with(wait=True)

    asyncio.run(asyncio.wait_for(run(), 6))


@pytest.mark.parametrize('stage', ['seed', 'slot', 'descriptors'])
def test_shutdown_interrupts_preparation_before_dma(producer, stage):
    async def run():
        worker, native_shutdown = producer
        worker.sender_loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        tid = 'pending'
        if stage == 'seed':
            class Seed(Future):
                def add_done_callback(self, fn):
                    super().add_done_callback(fn)
                    entered.set()

            tid = m.SEEDED_TRANSFER_PREFIX + tid
            worker._seeded_registration = Seed()
        else:
            await record_sender_pages(worker, pending=[])
            await record_sender_pages(worker, pending=[[1]])
        if stage == 'slot':
            class BlockedSlot(asyncio.Semaphore):
                async def acquire(self):
                    entered.set()
                    return await super().acquire()

            worker._write_slots = BlockedSlot(0)
        if stage == 'descriptors':
            async def paused(*args, **kwargs):
                entered.set()
                await asyncio.wait_for(asyncio.Event().wait(), 3)

            worker._build_transfer_params = paused

        async with sender_queue(worker) as io:
            io.enqueue({'D': (tid, [[2]])})
            await entered.wait()
            assert worker._registration.active == 1
            await asyncio.to_thread(worker.shutdown)
            await io.join()
            assert (await io.next()).err_reqs == ['D']
            if stage == 'seed':
                assert not worker._seeded_registration.done()
                worker._seeded_registration.set_result(None)
            else:
                assert not worker.reqs_need_send[tid].sending
            assert not worker._registration.active and not worker._grants.live
            assert worker._reserved_pull_count == 0
            worker._send_blocks.assert_not_called()
            native_shutdown.assert_called_once()

    asyncio.run(asyncio.wait_for(run(), 5))
