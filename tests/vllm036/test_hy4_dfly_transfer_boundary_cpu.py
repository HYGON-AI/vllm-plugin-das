# SPDX-License-Identifier: Apache-2.0
"""Actual Core sender descriptors for full P compute and N-1 D replay."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from test_hy4_mooncake_grouping_reuse import build, worker
from test_hy4_standard_pd_mooncake import config, request, scheduler
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as native
from vllm.v1.request import RequestStatus


def staged(n, *, standard=True, block_size=64):
    cfg = config(standard=standard, producer=True)
    cfg.cache_config.block_size = block_size
    obj = scheduler(cfg)
    obj.kv_cache_config.transfer_group_ids = [0, 1]
    req = request(n, producer=True)
    req.status = RequestStatus.FINISHED_LENGTH_CAPPED
    allocated = (n+block_size-1)//block_size
    groups = (list(range(10, 10+allocated)), list(range(40, 40+allocated)))
    original = tuple(list(g) for g in groups)
    assert obj.request_finished(req, groups) == (True, None)
    assert req.prompt_token_ids == list(range(n)) and req.num_prompt_tokens == n
    assert groups == original
    assert req.kv_transfer_params['transfer_id'] == 'xfer-same'
    stored_request, source = obj._reqs_need_send[req.request_id]
    assert stored_request is req
    return obj, req, source, groups


@pytest.mark.parametrize('n', [64, 65, 128, 129, 130, 192, 193])
@pytest.mark.parametrize('cached_blocks', [0, 1])
@pytest.mark.parametrize('ratio', [1, 2])
def test_sender_selects_committed_prefix_before_native_partial_hit_suffix(n, cached_blocks, ratio):
    _, _, source, _ = staged(n)
    committed_blocks = (n-1+63)//64
    remaining = committed_blocks-cached_blocks
    destination = [list(range(100, 100+remaining)), list(range(200, 200+remaining))]
    src, dst, lengths, errors, error = build(worker(2, ratio), source, destination,
                                            groups=(0, 1), native_builder=True)
    if remaining:
        assert src == [1000+(10+cached_blocks)*ratio*8, 2000+(40+cached_blocks)*ratio*8]
        assert dst == [10000+100*ratio*8, 20000+200*ratio*8]
        assert lengths == [remaining*ratio*8, remaining*ratio*8]
    else:
        assert src == dst == lengths == []
    assert errors == [] and error is None


@pytest.mark.parametrize('block_size', [32, 64, 128])
def test_metadata_uses_logical_scheduler_block_size(block_size):
    _, _, source, _ = staged(2*block_size+1, block_size=block_size)
    assert source == [[10, 11], [40, 41]]


def test_one_token_keeps_completion_marker_and_zero_copy_ack():
    _, req, source, _ = staged(1)
    assert source == [[], []] and bool(source)
    obj = worker(2)
    obj._kv_lease_duration = None
    obj.reqs_need_send = {'xfer-same': native.SendBlockMeta(
        p_req_id=req.request_id, transfer_id='xfer-same',
        local_block_ids=[], ready=asyncio.Event())}
    metadata = NS(kv_checksums={}, reqs_to_send={req.request_id: ('xfer-same', source)}, reqs_not_processed=set())
    asyncio.run(native.MooncakeConnectorWorker.record_send_reqs(obj, metadata))
    send = obj.reqs_need_send['xfer-same']
    assert send.ready.is_set() and send.local_block_ids == [[], []]
    assert build(obj, source, [[], []], groups=(0, 1), native_builder=True) == ([], [], [], [], None)


def test_legacy_dfly_keeps_native_source_list():
    _, _, source, original = staged(129, standard=False)
    assert source == list(original)


def test_aborted_producer_keeps_native_not_processed_lifecycle():
    obj = scheduler(config(producer=True))
    req = request(129, producer=True)
    req.status = RequestStatus.FINISHED_ABORTED
    assert obj.request_finished(req, ([10, 11, 12],)) == (False, None)
    assert req.request_id not in obj._reqs_need_send
    assert 'xfer-same' in obj._reqs_not_processed
