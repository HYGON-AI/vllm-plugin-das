# SPDX-License-Identifier: Apache-2.0
"""CPU-only Mooncake teardown with real event loops and a blocked writer."""
import asyncio
import importlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock

import pytest

os.environ.setdefault("VLLM_PLUGINS", "__disabled__")

from vllm_hcu.patch.platform.framework_opt import patch_mooncake_connector


@pytest.fixture
def mc():
    return importlib.import_module(patch_mooncake_connector.TARGET_MODULE)


@pytest.fixture
def worker(mc):
    value = object.__new__(mc.MooncakeConnectorWorker)
    value._shutdown_lock = threading.RLock()
    value._closing = False
    value._sender_local = threading.local()
    value.async_zmq_ctx = Mock()
    yield value
    value.shutdown()


def _start_loop(mc, worker, *, sender=False):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=mc._async_loop, args=(loop,), daemon=True)
    if sender:
        worker.sender_loop, worker._sender_listener_t = loop, thread
    else:
        worker.receiver_loop, worker._mooncake_receiver_t = loop, thread
    started = threading.Event()
    loop.call_soon(started.set)
    thread.start()
    assert started.wait(5)
    return loop, thread


def test_connector_shutdown_drains_pending_bootstrap_and_is_idempotent(mc, worker):
    connector = object.__new__(mc.MooncakeConnector)
    connector.connector_worker = worker
    worker._remote_agents, worker._pending_bootstrap_queries = {}, {}
    loop, thread = _start_loop(mc, worker)
    started, closed = threading.Event(), threading.Event()

    async def bootstrap(addr):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    worker._connect_to_prefiller_bootstrap = bootstrap
    pull = mc.PullReqMeta("d", "x", [[1]], "engine", "http://producer")
    future = asyncio.run_coroutine_threadsafe(
        worker.handle_new_engine_id("engine", {"d": pull}), loop
    )
    assert started.wait(5)
    connector.shutdown()
    assert future.cancelled() and closed.is_set()
    assert not worker._pending_bootstrap_queries
    assert loop.is_closed() and not thread.is_alive()
    connector.shutdown()
    worker.async_zmq_ctx.term.assert_called_once()
    connector.connector_worker = None
    connector.shutdown()  # Scheduler role.


def test_shutdown_closes_listener_socket_before_context_during_registration(mc, worker):
    loop, thread = _start_loop(mc, worker, sender=True)
    worker.hostname = "localhost"
    worker.bootstrap_server = Mock()
    started = threading.Event()
    order = []
    worker.async_zmq_ctx.socket.return_value.close.side_effect = (
        lambda **kwargs: order.append("socket")
    )
    worker.async_zmq_ctx.term.side_effect = lambda: order.append("context")

    async def register():
        started.set()
        await asyncio.Event().wait()

    worker.register_worker_with_bootstrap = register
    future = asyncio.run_coroutine_threadsafe(
        worker._mooncake_sender_listener(threading.Event()), loop
    )
    assert started.wait(5)
    worker.shutdown()
    assert future.cancelled() and order == ["socket", "context"]
    assert loop.is_closed() and not thread.is_alive()
    worker.shutdown()
    worker.bootstrap_server.shutdown.assert_called_once()


@pytest.mark.parametrize("cancel", [False, True])
def test_shutdown_waits_for_dma_and_runs_unpin_before_returning(mc, worker, cancel):
    loop, thread = _start_loop(mc, worker, sender=True)
    started, resume, joining = threading.Event(), threading.Event(), threading.Event()

    class Executor(ThreadPoolExecutor):
        def shutdown(self, **kwargs):
            joining.set()
            super().shutdown(**kwargs)

    def write(*args):
        started.set()
        assert resume.wait(5)
        return 0

    worker._sender_executor = Executor(max_workers=1)
    worker._send_blocks = write
    worker._step5_aux = Mock()
    worker._build_transfer_params = AsyncMock(return_value=([1], [2], [16], [], None))
    entry = mc.SendBlockMeta("p", "x", [[1]], asyncio.Event())
    worker.reqs_need_send = {"x": entry}
    meta = mc.MooncakeXferMetadata(
        remote_hostname="localhost", remote_port=1234, remote_tp_rank=0, remote_tp_size=2,
        req_blocks={"d": ("x", [[2]])}, kv_caches_base_addr=[], block_lens=[], kv_block_lens=[],
    )
    future = asyncio.run_coroutine_threadsafe(
        worker._send_ready_batch(
            [("d", entry)], meta, [], [], [0, 1], mc.MooncakeXferResponseStatus.FINISH,
        ), loop,
    )
    stopper = threading.Thread(target=worker.shutdown, daemon=True)
    try:
        assert started.wait(5)
        if cancel:
            assert future.cancel()
        stopper.start()
        assert joining.wait(5) and stopper.is_alive()
        assert entry.sending_ranks == {0}
        worker._step5_aux.unpin_source.assert_not_called()
        worker.async_zmq_ctx.term.assert_not_called()
    finally:
        resume.set()
        if stopper.ident is not None:
            stopper.join(5)
    assert future.done() and not stopper.is_alive()
    assert loop.is_closed() and not thread.is_alive()
    assert not entry.sending_ranks
    worker._step5_aux.unpin_source.assert_called_once_with(entry.snapshot_generation)
    worker.async_zmq_ctx.term.assert_called_once()


def test_shutdown_from_own_thread_never_joins_itself(mc, worker):
    loop, thread = _start_loop(mc, worker)
    returned = threading.Event()

    def stop():
        worker.shutdown()
        returned.set()

    loop.call_soon_threadsafe(stop)
    assert returned.wait(5)
    worker.shutdown()
    assert loop.is_closed() and not thread.is_alive()
    worker.async_zmq_ctx.term.assert_called_once()


@pytest.mark.parametrize("closed", [True, False])
def test_finalizer_does_not_reenter_teardown_with_cleared_globals(mc, worker, monkeypatch, closed):
    if closed:
        worker.shutdown()
    with monkeypatch.context() as patch:
        patch.setattr(mc, "threading", None)
        patch.setattr(mc, "sys", None)
        worker.__del__()
    worker.shutdown()
    worker.async_zmq_ctx.term.assert_called_once()


def test_partial_startup_does_not_join_unstarted_threads_or_cancel_callers(mc, worker):
    worker.sender_loop = asyncio.new_event_loop()
    worker._sender_listener_t = threading.Thread()
    worker._sender_executor = Mock()

    async def run():
        other = asyncio.create_task(asyncio.sleep(0, result="ok"))
        worker.shutdown()
        assert await other == "ok"
        assert asyncio.get_running_loop().is_running()

    asyncio.run(run())
    assert worker.sender_loop.is_closed()
    worker._sender_executor.shutdown.assert_called_once_with(wait=True)
