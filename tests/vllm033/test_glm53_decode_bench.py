# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_vllm_das.glm53_decode_bench import Glm53DecodeBenchConnector
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
    DecodeBenchConnectorScheduler,
)


@pytest.mark.parametrize("method,block_ids", [
    ("request_finished", [3]),
    ("request_finished_all_groups", ([3], [5])),
])
def test_finish_forwards_block_ids_and_clears_both_bookkeeping_tables(
    monkeypatch, method, block_ids,
):
    scheduler = DecodeBenchConnectorScheduler.__new__(DecodeBenchConnectorScheduler)
    scheduler._filled_requests = set()
    monkeypatch.setattr(
        DecodeBenchConnector, "__init__",
        lambda self, *args: setattr(self, "connector_scheduler", scheduler),
    )
    parent = getattr(DecodeBenchConnector, method)
    forward = Mock(side_effect=parent)

    def call_parent(self, request, ids):
        return forward(self, request, ids)

    monkeypatch.setattr(DecodeBenchConnector, method, call_parent)
    transfer = SimpleNamespace(get_from_extra_config=lambda name, default: default)
    connector = Glm53DecodeBenchConnector(
        SimpleNamespace(kv_transfer_config=transfer), None, None,
    )
    request = SimpleNamespace(request_id="completed")
    connector._computed_before_fill[request.request_id] = 32
    scheduler._filled_requests.add(request.request_id)

    assert getattr(connector, method)(request, block_ids) == (False, None)
    forward.assert_called_once_with(connector, request, block_ids)
    assert request.request_id not in connector._computed_before_fill
    assert request.request_id not in scheduler._filled_requests
