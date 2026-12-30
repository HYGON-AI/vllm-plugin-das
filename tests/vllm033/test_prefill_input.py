# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the real v0.33 request constructor and async scheduler."""
import gc
import time
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_spf_port import big_setup, scheduler_for_plan
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request, RequestStatus

from hcu_vllm_das import dsa_cache_scheduler as sched
from hcu_vllm_das.prefill_input import LivePrefix, install_input_reuse


def packet(ids, salt="test", client=0, outputs=1):
    return EngineCoreRequest(
        request_id="r", prompt_token_ids=ids, mm_features=None,
        sampling_params=SamplingParams(max_tokens=outputs), pooling_params=None,
        arrival_time=time.time(), lora_request=None, cache_salt=salt,
        data_parallel_rank=None, client_index=client,
    )


@pytest.fixture
def native():
    init_none_hash(sha256)
    return get_request_block_hasher(32, sha256)


@pytest.mark.parametrize("position", [0, 31, 511, 512, 1023, 58880, 65535, None])
def test_exact_prefix_and_native_continuation(native, position):
    cache = LivePrefix(32)
    calls = []

    def record(req):
        calls.append(len(req.block_hashes))
        return native(req)

    process = cache.wrap(record)
    ids = list(range(65536))
    packet_a = packet(ids)
    live = [Request.from_engine_core_request(packet_a, process) for _ in range(2)]
    new_ids = ids.copy()
    if position is not None:
        new_ids[position] += 1
    q = packet(new_ids)
    a = Request.from_engine_core_request(q, native)
    b = Request.from_engine_core_request(q, process)
    assert calls == [0, 2048, (65536 if position is None else position) // 512 * 16]
    assert a.block_hashes == b.block_hashes
    assert b.block_hashes is not live[1].block_hashes
    for req in (a, b):
        req.append_output_token_ids([123] * 32)
    assert a.block_hashes == b.block_hashes and calls[-1] == 2048


@pytest.mark.parametrize("change", ["salt", "client", "disabled", "no_salt", "decode", "short"])
def test_scope_changes_and_bypass(native, change):
    cache = LivePrefix(32)
    calls = []

    def record(req):
        calls.append(len(req.block_hashes))
        return native(req)

    process = cache.wrap(record)
    q = packet([7] * 16384)
    live = [Request.from_engine_core_request(q, process) for _ in range(2)]
    if change == "client":
        q.client_index += 1
    elif change == "salt":
        q.cache_salt = "other"
    elif change == "no_salt":
        q.cache_salt = None
    elif change == "disabled":
        q.sampling_params.skip_reading_prefix_cache = True
    elif change == "short":
        q.prompt_token_ids = q.prompt_token_ids[:4096]
    else:
        q.sampling_params.max_tokens = 3
    live.append(Request.from_engine_core_request(q, process))
    assert calls == [0, 512, 0]
    assert live[-1].block_hashes == Request.from_engine_core_request(q, native).block_hashes


@pytest.mark.parametrize("field", ["mm_features", "prompt_embeds", "prompt_is_token_ids", "lora_request"])
def test_special_input_uses_native(native, field):
    req = Request.from_engine_core_request(packet([1] * 8192), None)
    setattr(req, field, object())
    cache = LivePrefix(32)
    assert cache.wrap(lambda r: r)(req) is req
    assert not cache._live


@pytest.mark.parametrize("size", [32, 64])
def test_capped_snapshot_and_recovery_after_misses(size):
    init_none_hash(sha256)
    native = get_request_block_hasher(size, sha256)
    cache = LivePrefix(size)
    calls = []

    def record(req):
        calls.append(len(req.block_hashes))
        return native(req)

    process = cache.wrap(record)
    live = []
    for token in (1, 1, 2, 3, 3, 3):
        q = packet([token] * 66561)
        live.append(Request.from_engine_core_request(q, process))
        assert live[-1].block_hashes == Request.from_engine_core_request(q, native).block_hashes
        if len(live) in (3, 4):
            _, chunks, hashes, pending = cache._live[live[-1]]
            assert len(chunks) == 1 and len(hashes) == 16 and not pending
    assert calls == [0, 65536 // size, 0, 0, 16, 65536 // size]


def test_drop_owner_and_reset_during_hash(native):
    cache = LivePrefix(32)
    q = packet([2] * 8192)
    process = cache.wrap(native)
    live = [Request.from_engine_core_request(q, process) for _ in range(2)]
    assert len(cache._live) == 1
    owner = weakref.ref(live.pop())
    gc.collect()
    assert owner() is None and not cache._live

    def reset(req):
        cache.clear()
        return native(req)

    live.append(Request.from_engine_core_request(q, cache.wrap(reset)))
    assert not cache._live


@pytest.mark.parametrize("enabled", [False, True])
def test_core_entrypoint_and_fcfs_budget(native, monkeypatch, enabled):
    monkeypatch.setenv("VLLM_HCU_DSV41_SLO_SCHEDULING", "0")
    monkeypatch.delenv("AX_TRA155_SPF", raising=False)
    monkeypatch.setattr(EngineCore, "preprocess_add_request", EngineCore.preprocess_add_request)
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", EngineCore.step_with_batch_queue)
    cfg, _, plan = big_setup(False)
    cfg.scheduler_config.max_num_seqs = 32
    cfg.additional_config.update(hcu_prefill_batch_wait_ms=8,
                                 hcu_prefill_reuse_block_hashes=enabled)
    scheduler = scheduler_for_plan(cfg, plan, True, False, True, hash_block_size=32)
    assert bool(scheduler._hcu_input_prefix) == enabled
    assert scheduler._prefill_batch_wait == .008
    core = EngineCore.__new__(EngineCore)
    core.mm_receiver_cache = None
    core.scheduler = scheduler
    starts = []

    def record(req):
        starts.append(len(req.block_hashes))
        return native(req)

    core.request_block_hasher = record
    install_input_reuse()
    hook = EngineCore.preprocess_add_request
    install_input_reuse()
    assert EngineCore.preprocess_add_request is hook
    # Hold the clock fixed to test the budget independently of CPU speed.
    monkeypatch.setattr(sched, "time", SimpleNamespace(monotonic=lambda: 100.0))
    prefix = [1] * 58880
    seed, _ = core.preprocess_add_request(packet(prefix))
    manager = scheduler.kv_cache_manager
    assert manager.allocate_slots(seed, len(prefix)) is not None
    manager.free(seed)
    del seed
    for i in range(5):
        q = packet(prefix + [i + 2] * 6656)
        q.request_id = str(i)
        req, _ = core.preprocess_add_request(q)
        scheduler.add_request(req)
        assert scheduler._wait_before_submit() == (i < 4)
    assert starts[-3:] == ([1840] * 3 if enabled else [0] * 3)
    step = scheduler.schedule()
    assert list(step.num_scheduled_tokens.values()) == [6656] * 4 + [6144]
    if enabled:
        with patch.object(sched.AsyncScheduler, "reset_prefix_cache", return_value=True):
            assert scheduler.reset_prefix_cache()
        assert not scheduler._hcu_input_prefix._live


def test_finish_and_abort_release_the_right_owner(native):
    scheduler = object.__new__(sched.IndependentAsyncScheduler)
    cache = scheduler._hcu_input_prefix = LivePrefix(32)
    process = cache.wrap(native)
    q = packet([1] * 16384)
    older = Request.from_engine_core_request(q, process)
    newest = Request.from_engine_core_request(q, process)
    with patch.object(sched.AsyncScheduler, "_free_request", return_value=(None, None)) as free:
        older.status = RequestStatus.FINISHED_STOPPED
        scheduler._free_request(older)
        assert newest in cache._live
        newest.status = RequestStatus.FINISHED_ABORTED
        assert scheduler._free_request(newest, delay_free_blocks=True) == (None, None)
        free.assert_called_with(newest, delay_free_blocks=True)
        assert not cache._live
