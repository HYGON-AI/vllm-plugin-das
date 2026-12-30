# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed Core allocator and Mooncake planner, without HCU."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorScheduler,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.request import Request, RequestStatus

from hcu_vllm_das.models.hy_v4_flash.mooncake_prefix import remote_prefix_hit
from hcu_vllm_das.models.hy_v4_flash.prompt_transport import (
    FlashAsyncScheduler,
    FlashScheduler,
)


def _setup(cls=FlashAsyncScheduler, eagle=False):
    init_none_hash(sha256)
    common = dict(num_kv_heads=1, head_size=64, dtype=torch.uint8, block_size=16)
    groups = [
        KVCacheGroupSpec(["mla"], MLAAttentionSpec(**common)),
        KVCacheGroupSpec(["swa"], SlidingWindowMLASpec(**common, sliding_window=32)),
        KVCacheGroupSpec(["index"], MLAAttentionSpec(**common, tokens_per_state=4)),
        KVCacheGroupSpec(["tail"], CircularBufferSpec(**common)),
    ]
    plan = KVCacheConfig(num_blocks=1024, kv_cache_tensors=[], kv_cache_groups=groups)
    config = NS(cache_config=NS(block_size=16),
                kv_transfer_config=NS(kv_role="kv_consumer"),
                scheduler_config=NS(disable_hybrid_kv_cache_manager=False))
    scheduler = object.__new__(cls)
    scheduler.block_size = 16
    scheduler.kv_cache_manager = KVCacheManager(plan, 4096, 16, 16, use_eagle=eagle)
    scheduler.connector = object.__new__(MooncakeConnector)
    scheduler.connector._kv_cache_config = plan
    scheduler.connector.connector_scheduler = MooncakeConnectorScheduler(config, "D", plan)
    scheduler.aux_output_connector = None
    scheduler.recompute_kv_load_failures = False
    scheduler.prefix_replay_tokens = 0
    scheduler.prefix_replay_group_ids = ()
    scheduler.failed_recving_kv_req_ids = set()
    scheduler.finished_recving_kv_req_ids = set()
    return scheduler


def _request(name, prefix=256, tail=128, token=2):
    request = Request(name, [1] * prefix + [token] * tail, SamplingParams(max_tokens=8),
                      None, block_hasher=get_request_block_hasher(16, sha256))
    request.kv_transfer_params = dict(
        do_remote_prefill=True, remote_bootstrap_addr="mock", remote_engine_id="P",
        transfer_id=name,
    )
    return request


def _receive(scheduler, request, blocks=None, hit=0):
    manager = scheduler.kv_cache_manager
    connector = scheduler.connector
    external, asynchronous = connector.get_num_new_matched_tokens(request, hit)
    assert asynchronous and external == request.num_tokens - hit
    assert manager.allocate_slots(
        request, 0, new_computed_blocks=blocks, num_new_computed_tokens=hit,
        num_external_computed_tokens=external, delay_cache_blocks=True,
        full_sequence_must_fit=True,
    ) is not None
    allocated = manager.get_blocks(request.request_id)
    connector.update_state_after_alloc(request, allocated, external)
    return connector.connector_scheduler._reqs_need_recv[request.request_id][1]


def _seed(scheduler):
    req = _request("seed", token=3)
    _receive(scheduler, req)
    manager = scheduler.kv_cache_manager
    manager.cache_blocks(req, req.num_tokens)
    manager.free(req)


@pytest.mark.parametrize("cls", [FlashScheduler, FlashAsyncScheduler])
@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("tail", [32, 33, 37, 48, 126, 128])
def test_transfer_only_suffix_and_fresh_window(cls, eagle, tail):
    scheduler = _setup(cls, eagle)
    _seed(scheduler)
    manager = scheduler.kv_cache_manager
    original = manager.coordinator.attention_groups
    req = _request("next", tail=tail)
    assert manager.get_computed_blocks(req)[1] == 0
    blocks, hit, _, diverged = scheduler._get_local_prefix_cache_hit(req)
    assert hit == 256 - 16 * eagle and not diverged
    assert [len(g) for g in blocks.blocks] == [hit // 16, 0, hit // 16, 0]
    assert manager.coordinator.attention_groups is original
    assert manager.get_computed_blocks(req)[1] == 0
    transfer = _receive(scheduler, req, blocks, hit)
    full = (req.num_tokens + 15) // 16
    suffix = full - hit // 16
    window = full - (req.num_tokens - 32) // 16
    assert [len(g) for g in transfer] == [suffix, window, suffix, 1]
    cached = {block.block_id for group in blocks.blocks for block in group}
    assert all(not cached.intersection(group) for group in transfer)
    # No local prefix may be advertised for the new suffix until ACK.
    assert manager.get_computed_blocks(req)[1] == 0
    req.num_computed_tokens = req.num_tokens
    scheduler.finished_recving_kv_req_ids.add(req.request_id)
    scheduler._update_waiting_for_remote_kv(req)
    assert req.num_computed_tokens == req.num_tokens - 1
    assert not scheduler.finished_recving_kv_req_ids
    manager.free(req)


def test_load_failure_does_not_publish_or_resume_unreceived_suffix():
    scheduler = _setup()
    _seed(scheduler)
    req = _request("failed")
    manager = scheduler.kv_cache_manager
    blocks, hit, _, _ = scheduler._get_local_prefix_cache_hit(req)
    assert hit == 256
    _receive(scheduler, req, blocks, hit)
    req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    req.num_computed_tokens = req.num_tokens
    scheduler.requests = {req.request_id: req}
    assert scheduler._handle_failed_recving({req.request_id}) == {req.request_id}
    assert not scheduler.failed_recving_kv_req_ids
    manager.free(req)
    assert scheduler._get_local_prefix_cache_hit(_request("retry"))[1] == 256


@pytest.mark.parametrize("case", [
    "short", "miss", "incomplete", "skip", "resume", "recompute", "replay",
    "aux", "local", "producer", "missing_window", "different_connector", "rewind",
])
def test_unsupported_transfer_keeps_native_lookup(case):
    scheduler = _setup()
    _seed(scheduler)
    req = _request("next", prefix=0 if case == "miss" else 256,
                   tail={"short": 30, "rewind": 127}.get(case, 128))
    if case == "incomplete":
        del req.kv_transfer_params["transfer_id"]
    elif case == "skip":
        req.skip_reading_prefix_cache = True
    elif case == "resume":
        req.resumable = True
    elif case == "recompute":
        scheduler.recompute_kv_load_failures = True
    elif case == "replay":
        scheduler.prefix_replay_tokens = 32
    elif case == "aux":
        scheduler.aux_output_connector = object()
    elif case == "local":
        req.kv_transfer_params["do_remote_prefill"] = False
    elif case == "producer":
        scheduler.connector.connector_scheduler.is_kv_consumer = False
    elif case == "missing_window":
        scheduler.connector.get_loaded_kv_cache_group_ids = lambda req: (0, 2, 3)
    elif case == "different_connector":
        scheduler.connector = object()
    assert remote_prefix_hit(scheduler, req, None) is None
