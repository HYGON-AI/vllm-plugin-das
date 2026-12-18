# SPDX-License-Identifier: Apache-2.0
"""Exercise the public Layer Split connector shutdown path."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import AsyncMock, Mock

import pytest

from hcu_vllm_das import mooncake_layer_split as m
from test_mooncake_layer_split import bare_worker


def make_connector(worker):
    connector = m.HcuLayerSplitMooncakeConnector.__new__(m.HcuLayerSplitMooncakeConnector)
    connector.connector_scheduler = None
    connector.connector_worker = worker
    return connector


@pytest.mark.parametrize("producer", [False, True])
def test_public_shutdown_joins_worker_once(monkeypatch, producer):
    worker = bare_worker()
    worker.is_kv_producer = producer
    worker.is_kv_consumer = not producer
    connector = make_connector(worker)
    native = Mock()
    monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native)
    worker.async_zmq_ctx = object()
    if producer:
        worker._sender_executor = Mock()
    try:
        connector.shutdown()
        connector.shutdown()
        assert not worker._registration.open
        native.assert_called_once()
        if producer:
            worker._sender_executor.shutdown.assert_called_once_with(wait=True)
    finally:
        del worker.async_zmq_ctx


def test_public_shutdown_propagates_unconfirmed_write(monkeypatch):
    worker = bare_worker()
    connector = make_connector(worker)
    reg = worker._registration
    assert reg.acquire()
    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0)
    try:
        with pytest.raises(RuntimeError, match='not drained'):
            connector.shutdown()
        assert not reg.open and reg.active == 1
    finally:
        reg.release()
        worker.shutdown()


@pytest.mark.parametrize('outcome', ['delayed', 'timeout', 'failed'])
def test_shutdown_drains_publication_without_write_grants(monkeypatch, outcome):
    worker = bare_worker()
    worker.is_kv_producer = True
    worker.async_zmq_ctx = object()
    worker.sender_loop = loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    queried, ready, draining = threading.Event(), threading.Event(), threading.Event()

    def query():
        queried.set()
        return ready.is_set()

    def stop():
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        assert not thread.is_alive()

    native = Mock(side_effect=stop)
    unregister = Mock()
    monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'shutdown', native)
    monkeypatch.setattr(m.core.MooncakeConnectorWorker, 'unregister_kv_caches', unregister)
    monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 10)
    drain = worker._registration.drain

    def observe_drain(timeout):
        draining.set()
        drain(timeout)

    monkeypatch.setattr(worker._registration, 'drain', observe_drain)
    meta = m.core.MooncakeConnectorMetadata()
    meta.reqs_to_send['p'] = ('t', [[1]])
    worker.record_send_reqs = AsyncMock(side_effect=ValueError('publish') if outcome == 'failed' else None)
    connector = make_connector(worker)
    thread.start()
    try:
        worker._start_load_kv_async_fence(meta, Mock(query=query))
        assert queried.wait(5) and not worker._registration.active
        if outcome == 'timeout':
            monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 0)
            with pytest.raises(RuntimeError, match='publications not drained'):
                connector.shutdown()
            assert worker._tra170_publications and loop.is_running()
            with pytest.raises(RuntimeError, match='not drained'):
                worker.unregister_kv_caches()
            unregister.assert_not_called()
            native.assert_not_called()
            monkeypatch.setattr(m.envs, 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT', 10)
            draining.clear()
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(connector.shutdown)
            try:
                assert draining.wait(5) and loop.is_running() and not result.done()
                native.assert_not_called()
                with pytest.raises(RuntimeError, match='admission closed'):
                    worker._start_load_kv_async_fence(meta, None)
            finally:
                ready.set()
            if outcome == 'failed':
                with pytest.raises(RuntimeError, match='sender failed'):
                    result.result(5)
                with pytest.raises(RuntimeError, match='sender failed'):
                    worker.unregister_kv_caches()
                assert loop.is_running() and not getattr(worker, '_shutdown_complete', False)
                native.assert_not_called()
                unregister.assert_not_called()
                return
            result.result(5)
        worker.record_send_reqs.assert_awaited_once_with(meta)
        assert not loop.is_running() and not worker._tra170_publications
        connector.shutdown()
        native.assert_called_once()
        worker.unregister_kv_caches()
        worker.unregister_kv_caches()
        assert unregister.call_count == 2
    finally:
        ready.set()
        if thread.is_alive():
            stop()
        loop.close()
        worker._tra170_send_error = None  # Test-only cleanup after an injected failure.
        del worker.async_zmq_ctx
