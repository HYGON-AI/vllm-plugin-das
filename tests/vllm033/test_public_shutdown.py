# SPDX-License-Identifier: Apache-2.0
"""Exercise the public Layer Split connector shutdown path."""
from unittest.mock import Mock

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
