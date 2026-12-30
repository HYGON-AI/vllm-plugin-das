# SPDX-License-Identifier: Apache-2.0
"""CPU scheduling contracts for overlapping PCP8 prefill batches."""

import pickle
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from test_dsa_cache_pools import request
from test_spf_port import big_scheduler
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.request_queue import PriorityRequestQueue, SchedulingPolicy
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from hcu_vllm_das import dsa_cache_scheduler as sched
from hcu_vllm_das.agentx_slo import PrefillSLO
from hcu_vllm_das.dsa_prefill_pages import prefill_requests


@pytest.fixture
def producer(monkeypatch):
    # Use the real independent pools and AsyncScheduler without an RDMA peer.
    for key in ("AX_TRA155_SPF", "AX_PREFIX_MODE", "AX_TRA158_WAIT_S",
                "AX_SPF_MEDIUM_SLOT", "AX_SPF_SLACK", "AX_SPF_FAIR", "AX_SPF_COHORT",
                "AX_SPF_SLO", "AX_SPF_BALANCE", "AX_SPF_HEADROOM", "AX_SPF_MEDIUM_DEADLINE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VLLM_HCU_DSV41_SLO_SCHEDULING", "1")
    monkeypatch.setattr(sched, "is_layer_split_mooncake_producer", lambda cfg: True)
    clock = NS(now=100.0)
    monkeypatch.setattr(sched, "time", NS(monotonic=lambda: clock.now))
    engine = big_scheduler(True, False)
    engine.structured_output_manager.accept_tokens = lambda *args, **kwargs: True
    engine._prefill_batch_wait = 0.008
    return engine, clock


def add(engine, key, size):
    req = request(key, size)
    req.max_tokens = req.sampling_params.max_tokens = 1
    engine.add_request(req)
    return req


def retire(engine, batch, samples):
    keys = list(batch.num_scheduled_tokens)
    return engine.update_from_output(batch, ModelRunnerOutput(
        req_ids=keys, req_id_to_index={key: i for i, key in enumerate(keys)},
        sampled_token_ids=[samples.get(key, []) for key in keys]))


def test_idle_gate_does_not_enqueue_empty_batches(producer, monkeypatch):
    scheduler, clock = producer
    core = NS(scheduler=scheduler, batch_queue=deque())
    step = Mock(return_value=({}, True))
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", step)
    sched._install_async_prefill_wait()
    wrapper = EngineCore.step_with_batch_queue
    sched._install_async_prefill_wait()
    assert wrapper is EngineCore.step_with_batch_queue
    add(scheduler, "first", 1024)
    assert wrapper(core) == (None, False)
    clock.now += 0.004
    add(scheduler, "second", 2048)
    assert wrapper(core) == (None, False)
    assert scheduler._prefill_deadline == pytest.approx(100.008)
    assert scheduler.has_requests() and not core.batch_queue
    step.assert_not_called()
    clock.now = scheduler._prefill_deadline
    assert wrapper(core) == ({}, True)
    step.assert_called_once_with(core)


@pytest.mark.parametrize("hit, wait", [(0, False), (32768, True)])
def test_async_wait_charges_uncached_tokens_and_replay(producer, monkeypatch, hit, wait):
    scheduler, clock = producer
    scheduler.prefix_replay_tokens = 128
    req = request("cached", 33792)
    req.max_tokens = req.sampling_params.max_tokens = 1
    req.block_hashes = [bytes([i % 256]) * 16 for i in range(528)]
    manager = scheduler.kv_cache_manager
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda r: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, hit, 0)) as probe:
        scheduler.add_request(req)
        assert scheduler._wait_before_submit() is wait
        if hit:
            step = Mock(return_value=({}, True))
            monkeypatch.setattr(EngineCore, "step_with_batch_queue", step)
            sched._install_async_prefill_wait()
            core = NS(scheduler=scheduler, batch_queue=deque([object()]))
            assert EngineCore.step_with_batch_queue(core) == ({}, True)
            step.assert_called_once_with(core)
            # 1024 uncached + 128 replay + 31616 fresh exactly fills a step.
            add(scheduler, "fresh", 31616)
            assert not scheduler._wait_before_submit()
            scheduler.finish_requests("fresh", RequestStatus.FINISHED_ABORTED)
            scheduler.finished_req_ids.clear()
            assert scheduler._wait_before_submit()
        clock.now = scheduler._prefill_deadline
        assert not scheduler._wait_before_submit()
        probe.assert_called_once()


def test_async_wait_does_not_discount_missing_or_stale_hits(producer):
    scheduler, clock = producer
    add(scheduler, "long", 33792)
    scheduler._spf_arrivals.pop("long")
    assert not scheduler._wait_before_submit()
    scheduler._spf_arrivals["long"] = (33791, 32768, clock.now)
    assert not scheduler._wait_before_submit()
    scheduler._spf_slo = None
    assert not scheduler._wait_before_submit()


@pytest.mark.parametrize("scheduled, batched", [
    (65536, 32768), (32768, 65536), (32768, 32768),
])
def test_async_wait_respects_both_token_limits(producer, scheduled, batched):
    scheduler, _ = producer
    scheduler.max_num_scheduled_tokens = scheduled
    scheduler.scheduler_config.max_num_batched_tokens = batched
    add(scheduler, "full", 32768)
    assert not scheduler._wait_before_submit()
    assert scheduler.schedule().num_scheduled_tokens == {"full": 32768}


def test_failed_local_reset_preserves_async_window(producer, monkeypatch):
    scheduler, _ = producer
    add(scheduler, "small", 1024)
    assert scheduler._wait_before_submit()
    monkeypatch.setattr(scheduler.kv_cache_manager, "reset_prefix_cache", lambda: False)
    assert not scheduler.reset_prefix_cache()
    assert scheduler._wait_before_submit()


@pytest.mark.parametrize("connector_failure", [False, True])
def test_reset_during_async_window_stops_waiting_for_cached_work(
        producer, monkeypatch, connector_failure):
    scheduler = big_scheduler(True, True, caching=True)
    scheduler._prefill_batch_wait = 0.008
    manager = scheduler.kv_cache_manager
    init_none_hash(sha256)
    hasher = get_request_block_hasher(8, sha256)
    seed = request("seed", 32768)
    seed.block_hashes = hasher(seed)
    assert manager.allocate_slots(seed, 32768) is not None
    manager.free(seed)
    req = request("cached", 33792)
    req.max_tokens = req.sampling_params.max_tokens = 1
    req.block_hashes = hasher(req)
    scheduler.add_request(req)
    assert scheduler._spf_arrivals["cached"][1] == 32768
    assert scheduler._wait_before_submit()
    started = scheduler._spf_arrivals["cached"][2]
    if connector_failure:
        monkeypatch.setattr(scheduler, "reset_connector_cache", lambda: False)
    assert scheduler.reset_prefix_cache(reset_connector=connector_failure) is not connector_failure
    assert scheduler._spf_arrivals["cached"][2] == started
    assert manager.get_computed_blocks(req)[1] == 0
    assert not scheduler._wait_before_submit()
    assert scheduler.schedule().num_scheduled_tokens == {"cached": 32768}


def test_real_batch_queue_waits_then_submits_one_sorted_batch(producer, monkeypatch):
    scheduler, clock = producer
    # Restore the class method after the test even if installation raises.
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", EngineCore.step_with_batch_queue)
    sched._install_async_prefill_wait()
    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.batch_queue = deque(maxlen=2)
    core.batch_queue_size = 2
    core.is_mm_encoder_only = core.is_pooling_model = False
    core._should_throttle_prefills = lambda: False
    core.log_error_detail = lambda output: nullcontext()
    core.model_executor = NS(execute_model=Mock(return_value=Future()),
                             sample_tokens=Mock(return_value=Future()))
    add(scheduler, "larger", 8192)
    assert core.step_with_batch_queue() == (None, False)
    core.model_executor.execute_model.assert_not_called()
    clock.now += 0.004
    add(scheduler, "small", 128)
    assert core.step_with_batch_queue() == (None, False)
    clock.now += 0.005
    assert core.step_with_batch_queue() == (None, True)
    assert len(core.batch_queue) == 1
    _, batch, _ = core.batch_queue[0]
    assert list(batch.num_scheduled_tokens) == ["small", "larger"]
    core.model_executor.execute_model.assert_called_once_with(batch, non_block=True)


@pytest.mark.parametrize("reason", [
    "full", "queued", "push", "finished", "urgent", "disabled", "capacity", "leftover",
])
def test_wait_yields_to_work(producer, monkeypatch, reason):
    scheduler, clock = producer
    add(scheduler, "r", 32768 if reason == "full" else 128)
    core = NS(scheduler=scheduler, batch_queue=deque())
    if reason == "queued":
        core.batch_queue.append(object())
    elif reason == "push":
        scheduler.connector = NS(has_pending_push_work=lambda: True)
    elif reason == "finished":
        scheduler.finished_req_ids.add("old")
    elif reason == "urgent":
        scheduler._spf_arrivals["r"] = (128, 0, clock.now - 17.999)
    elif reason == "disabled":
        scheduler._prefill_batch_wait = 0
    elif reason == "capacity":
        scheduler.max_num_active_reqs = 1
    elif reason == "leftover":
        scheduler._prefill_deadline = None
    step = Mock(return_value=({}, True))
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", step)
    sched._install_async_prefill_wait()
    assert EngineCore.step_with_batch_queue(core) == ({}, True)
    step.assert_called_once_with(core)


def test_wait_only_then_cancel_and_rearm(producer):
    engine, clock = producer
    engine._spf = False
    engine._spf_slo = None
    add(engine, "original", 128)
    assert engine._wait_before_submit()
    engine.finish_requests("original", RequestStatus.FINISHED_ABORTED)
    clock.now += 1
    add(engine, "next", 64)
    assert engine._prefill_deadline == pytest.approx(clock.now + 0.008)
    assert not engine._spf_arrivals


@pytest.fixture
def fcfs(producer, monkeypatch):
    _, clock = producer
    monkeypatch.setenv("VLLM_HCU_DSV41_SLO_SCHEDULING", "0")
    engine = big_scheduler(True, False, caching=True)
    assert not engine._spf and engine._spf_slo is None
    engine._prefill_batch_wait = 0.008
    return engine, clock


def cached_request(index, hasher):
    # Only the prefix is shared. Identical suffixes would also hit the
    # earlier request's newly allocated blocks within this schedule.
    req = Request(request_id=str(index), prompt_token_ids=[1] * 58880 + [index + 2] * 6656,
                  sampling_params=SamplingParams(max_tokens=1), pooling_params=None)
    req.block_hashes = hasher(req)
    return req


def test_fcfs_cached_batch_fills_budget_in_arrival_order(fcfs):
    engine, clock = fcfs
    manager = engine.kv_cache_manager
    init_none_hash(sha256)
    hasher = get_request_block_hasher(8, sha256)
    seed = request("seed", 58880)
    seed.block_hashes = hasher(seed)
    assert manager.allocate_slots(seed, 58880) is not None
    manager.free(seed)
    coordinator = manager.coordinator
    with patch.object(coordinator, "find_longest_cache_hit",
                      wraps=coordinator.find_longest_cache_hit) as probe:
        for i in range(5):
            req = cached_request(i, hasher)
            engine.add_request(req)
            clock.now += 0.001
            for _ in range(3):
                assert engine._wait_before_submit() is (i < 4)
            assert not req.num_computed_tokens
            assert engine._prefill_deadline == pytest.approx(100.008)
        assert probe.call_count == 5
    assert not engine._spf_arrivals
    batch = engine.schedule()
    assert list(batch.num_scheduled_tokens.items()) == [
        ("0", 6656), ("1", 6656), ("2", 6656), ("3", 6656), ("4", 6144)]
    assert not engine._prefill_wait_hits
    assert not engine._wait_before_submit()
    assert engine.schedule().num_scheduled_tokens == {"4": 512}


@pytest.mark.parametrize("hit,replay,wait", [
    (0, 0, False), (32768, 0, False), (32896, 0, True),
    (32896, 128, False), (58880, 128, True), (65536, 0, False),
])
def test_fcfs_wait_budget_includes_replay(fcfs, hit, replay, wait):
    engine, clock = fcfs
    engine.prefix_replay_tokens = replay
    req = add(engine, "one", 65536)
    req.block_hashes = [b"x"]
    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, hit, 0)) as probe:
        assert engine._wait_before_submit() is wait
        clock.now += 0.009
        assert not engine._wait_before_submit()
        probe.assert_called_once_with(req.block_hashes, 65535)


def test_fcfs_lazy_probe_and_reset(fcfs):
    engine, _ = fcfs
    req = add(engine, "r", 65536)
    req.block_hashes = [b"x"]
    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 58880, 0)) as probe:
        engine.finished_req_ids.add("done")
        assert not engine._wait_before_submit()
        probe.assert_not_called()
        engine.finished_req_ids.clear()
        assert engine._wait_before_submit()
        assert engine.reset_prefix_cache()
        assert not engine._prefill_wait_hits
        assert not engine._wait_before_submit()
        probe.assert_called_once()


def test_fcfs_cancel_reuse_id_reprobes_without_extending_window(fcfs):
    engine, clock = fcfs
    add(engine, "keep", 128)
    add(engine, "same", 65536).block_hashes = [b"old"]
    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit",
                      side_effect=[(None, 58880, 0), (None, 0, 0)]) as probe:
        assert engine._wait_before_submit()
        engine.finish_requests("same", RequestStatus.FINISHED_ABORTED)
        engine.finished_req_ids.clear()
        clock.now += 0.003
        add(engine, "same", 65536).block_hashes = [b"new"]
        assert not engine._wait_before_submit()
        assert engine._prefill_deadline == pytest.approx(100.008)
        assert probe.call_count == 2


def test_fcfs_prefix_probe_consumes_window(fcfs):
    engine, clock = fcfs
    add(engine, "one", 65536).block_hashes = [b"a"]
    add(engine, "two", 65536).block_hashes = [b"b"]

    def costly_probe(*args):
        clock.now += 0.009
        return None, 58880, 0

    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit",
                      side_effect=costly_probe) as probe:
        assert not engine._wait_before_submit()
        probe.assert_called_once()


def test_fcfs_admission_rechecks_invalidated_prefix(fcfs):
    engine, _ = fcfs
    init_none_hash(sha256)
    engine.add_request(cached_request(0, get_request_block_hasher(8, sha256)))
    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 58880, 0)):
        assert engine._wait_before_submit()
    # No blocks actually exist. Admission must run the full prompt.
    assert engine.schedule().num_scheduled_tokens == {"0": 32768}


def test_fcfs_no_prefix_read_and_cold_batch(fcfs):
    engine, _ = fcfs
    with patch.object(engine.kv_cache_manager.coordinator, "find_longest_cache_hit") as probe:
        for i in range(8):
            add(engine, str(i), 4096)
            assert engine._wait_before_submit() is (i < 7)
        probe.assert_not_called()
    assert engine.schedule().total_num_scheduled_tokens == 32768


def test_fcfs_overlap_collects_next_batch_without_delaying_a_full_step(fcfs, monkeypatch):
    engine, clock = fcfs
    core = NS(scheduler=engine, batch_queue=deque())
    issued = []

    def submit(core):
        batch = engine.schedule()
        issued.append(batch.num_scheduled_tokens)
        core.batch_queue.appendleft((Future(), batch, Future()))
        return None, True

    monkeypatch.setattr(EngineCore, "step_with_batch_queue", submit)
    sched._install_async_prefill_wait()
    step = EngineCore.step_with_batch_queue
    add(engine, "first", 32768)
    assert step(core) == (None, True)
    clock.now += .002
    add(engine, "next", 6656)
    assert step(core) == (None, False)
    assert issued == [{"first": 32768}]
    clock.now += .003
    add(engine, "fill", 26112)
    assert step(core) == (None, True)
    assert issued[1] == {"next": 6656, "fill": 26112}


def test_overlap_yields_to_lazy_multiproc_response(fcfs, monkeypatch):
    from vllm.v1.executor.multiproc_executor import FutureWrapper

    engine, clock = fcfs
    add(engine, "first", 32768)
    # The response is buffered, but v0.33 only drains it inside result().
    read = Mock(return_value="ready")
    future = FutureWrapper(deque(), read)
    queue = deque([(future, engine.schedule(), Future())])
    engine._prefill_overlap_deadline = clock.now + .008
    add(engine, "next", 6656)
    assert not future.done()

    def consume(core):
        read.assert_not_called()
        return core.batch_queue.pop()[0].result(), False

    monkeypatch.setattr(EngineCore, "step_with_batch_queue", consume)
    sched._install_async_prefill_wait()
    core = NS(scheduler=engine, batch_queue=queue)
    assert EngineCore.step_with_batch_queue(core) == ("ready", False)
    read.assert_called_once_with()
    assert future.done()


@pytest.fixture
def priority(producer):
    engine, clock = producer
    engine._spf = False
    engine._spf_slo = None
    engine.scheduler_config.policy = "priority"
    engine.policy = SchedulingPolicy.PRIORITY
    engine.waiting = PriorityRequestQueue()
    engine.kv_holding_waiting = PriorityRequestQueue()
    return engine, clock


def test_priority_keeps_original_full_prompt_budget(priority):
    engine, _ = priority

    def cached_tokens(req):
        return 58880 if req.num_prompt_tokens == 65536 else 0

    with patch.object(engine, "_probe_prefill_prefix", side_effect=cached_tokens) as probe:
        add(engine, "small", 1024)
        assert engine._wait_before_submit()
        add(engine, "long", 65536)
        assert not engine._wait_before_submit()
        probe.assert_not_called()


def test_priority_never_arms_or_waits_for_overlap(priority, monkeypatch):
    engine, clock = priority
    add(engine, "first", 32768)
    core = NS(scheduler=engine, batch_queue=deque())
    step = Mock(return_value=(None, True))
    monkeypatch.setattr(EngineCore, "step_with_batch_queue", step)
    sched._install_async_prefill_wait()
    assert EngineCore.step_with_batch_queue(core) == (None, True)
    assert engine._prefill_overlap_deadline is None
    core.batch_queue.append((Future(), engine.schedule(), Future()))
    engine._prefill_overlap_deadline = clock.now + .008
    add(engine, "next", 6656)
    assert not engine._wait_before_submit(core.batch_queue)


@pytest.mark.parametrize("reason", [
    "done", "expired", "decode", "stale", "streaming", "capacity", "finished",
    "no_waiter", "no_window", "full_continuation", "new_decode", "connector",
    "unknown_future", "done_during_probe",
])
def test_fcfs_overlap_yields_to_active_work(fcfs, reason):
    engine, clock = fcfs
    r = add(engine, "first", 65536 if reason == "full_continuation" else 32768)
    future = Future()
    queue = deque([(future, engine.schedule(), Future())])
    engine._prefill_overlap_deadline = clock.now + .008
    clock.now += .004
    if reason != "no_waiter":
        new = add(engine, "next", 6656)
    if reason == "done":
        future.set_result(None)
    elif reason == "unknown_future":
        queue[0] = (object(), *queue[0][1:])
    elif reason == "done_during_probe":
        def finish_during_probe(req):
            future.set_result(None)
            return 0

        engine._probe_prefill_prefix = finish_during_probe
    elif reason == "expired":
        clock.now += .005  # Still inside the new request's 8 ms window.
    elif reason == "decode":
        r.max_tokens = 2
    elif reason == "stale":
        r.num_stale_output_tokens = 1
    elif reason == "streaming":
        engine.num_waiting_for_streaming_input = 1
    elif reason == "capacity":
        engine.max_num_active_reqs = 2
    elif reason == "finished":
        engine.finished_req_ids.add("old")
    elif reason == "no_window":
        engine._prefill_overlap_deadline = None
    elif reason == "new_decode":
        new.max_tokens = 10
    elif reason == "connector":
        engine.connector = NS(has_pending_push_work=lambda: True)
    assert not engine._wait_before_submit(queue)
    if reason == "done_during_probe":
        assert future.done()


def test_fcfs_overlap_counts_continuation_and_never_renews_deadline(fcfs):
    engine, clock = fcfs
    add(engine, "chunk", 32768 + 512)
    queue = deque([(Future(), engine.schedule(), Future())])
    engine._prefill_overlap_deadline = clock.now + .008
    clock.now += .003
    add(engine, "small", 6656)
    assert engine._wait_before_submit(queue)
    assert engine._prefill_deadline == pytest.approx(100.008)
    clock.now += .001
    add(engine, "fill", 25600)
    assert not engine._wait_before_submit(queue)
    assert engine.schedule().num_scheduled_tokens == {
        "chunk": 512, "small": 6656, "fill": 25600}


def test_async_slo_without_wait_never_installs_engine_hook(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_DSV41_SLO_SCHEDULING", "1")
    monkeypatch.setattr(sched, "is_layer_split_mooncake_producer", lambda cfg: True)
    with patch.object(sched, "_install_async_prefill_wait") as install:
        engine = big_scheduler(True, False)
    install.assert_not_called()
    assert engine._spf_slo is not None and not engine._prefill_batch_wait


def test_queued_outputs_do_not_hide_slo_or_release_slots(producer):
    engine, clock = producer
    slo = engine._spf_slo
    assert slo.balance and slo.headroom and engine._spf_max_wait == 90
    pending = [add(engine, key, 128) for key in ("a", "b")]
    first = engine.schedule()
    assert all(r.num_output_placeholders == 1 and r.num_in_flight_tokens == 128 for r in pending)
    assert not slo.recent
    clock.now += 0.01
    for key, size, age in (("late", 40000, 40), ("fresh", 64000, 15.5), ("short", 1024, 1)):
        add(engine, key, size)
        engine._spf_arrivals[key] = (size, 0, clock.now - age)
    with patch.object(sched, "_plan_spf", wraps=sched._plan_spf) as planner:
        second = engine.schedule()
    assert planner.call_args.kwargs["req_slots"] == engine.max_num_active_reqs - 2
    assert second.num_scheduled_tokens == {"short": 1024, "fresh": 31744}
    assert all(r in engine.running for r in pending)
    assert not slo.recent
    clock.now += 0.3
    retire(engine, first, {"a": [33], "b": [34]})
    assert slo.stats["samples"] == 2
    clock.now += 0.5
    retire(engine, second, {"short": [35]})
    assert slo.stats["samples"] == 3
    assert set(slo.starts) == {"fresh"}


def test_long_prompt_two_inflight_steps_count_only_first_token(producer):
    engine, clock = producer
    req = add(engine, "long", 40000)
    first = engine.schedule()
    assert not engine._wait_before_submit()
    clock.now += 0.01
    second = engine.schedule()
    assert req.num_in_flight_tokens == 40000
    assert req.num_output_placeholders == 1
    assert first.hcu_slo_started_at == 100
    assert second.hcu_slo_started_at == clock.now
    clock.now = 100.5
    retire(engine, first, {})
    assert req.num_in_flight_tokens == 7232
    assert not engine._spf_slo.recent
    assert engine._spf_slo.step_s == pytest.approx(0.9375)
    clock.now = 100.7
    retire(engine, second, {"long": [33]})
    assert engine._spf_slo.stats["samples"] == 1
    assert not engine._spf_slo.starts


def test_async_continuations_keep_per_batch_host_pages(producer):
    engine, _ = producer
    req = add(engine, "long", 90000)
    first = engine.schedule()
    second = engine.schedule()
    assert req.num_in_flight_tokens == 65536
    pages = tuple(tuple(group) for group in engine.kv_cache_manager.get_block_ids("long"))
    retire(engine, first, {})
    add(engine, "small", 128)
    third = engine.schedule()
    assert req.num_output_placeholders == 1
    # Serialization can lag behind admission of the next chunk.
    previous = prefill_requests(pickle.loads(pickle.dumps(second)))
    current = prefill_requests(pickle.loads(pickle.dumps(third)))
    assert previous["long"].num_computed_tokens == 32768
    assert previous["long"].block_ids == pages
    assert current["long"].num_computed_tokens == 65536
    assert current["long"].block_ids != pages
    assert current["small"].num_computed_tokens == 0
    retire(engine, second, {})
    retire(engine, third, {"long": [7], "small": [8]})
    assert engine._spf_slo.stats["samples"] == 2


@pytest.mark.parametrize("reason", ["stale", "placeholder", "disabled", "start"])
def test_async_unsafe_continuation_falls_back(producer, reason):
    engine, _ = producer
    req = add(engine, "long", 40000)
    engine.schedule()
    from vllm.v1.core.sched.output import SchedulerOutput
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens["long"] = 512
    out.scheduled_cached_reqs.req_ids = ["long"]
    out.scheduled_cached_reqs.num_computed_tokens = [32768]
    out.scheduled_cached_reqs.num_output_tokens = [0]
    if reason == "stale":
        req.num_stale_output_tokens = 1
    elif reason == "placeholder":
        req.num_output_placeholders = 1
    elif reason == "disabled":
        engine._spf = False
        engine._prefill_batch_wait = 0
    else:
        out.scheduled_cached_reqs.num_computed_tokens = [32767]
    with patch.object(sched.AsyncScheduler, "_update_after_schedule") as advance:
        engine._update_after_schedule(out)
        advance.assert_called_once_with(out)
    assert prefill_requests(out) is None


def test_abort_before_completion_does_not_report_first_token(producer):
    engine, _ = producer
    add(engine, "old", 512)
    out = engine.schedule()
    engine.finish_requests(["old"], RequestStatus.FINISHED_ABORTED)
    retire(engine, out, {"old": [7]})
    assert not engine._spf_slo.recent and not engine._spf_slo.starts


def test_overlap_uses_retirement_cadence_without_empty_or_idle_time():
    slo = PrefillSLO()
    slo.begin(10.0)
    slo.begin(10.1)
    slo.observe_async(10.5, 32768, [], 10.0)
    slo.observe_async(10.8, 0, [], None)
    slo.observe_async(11.0, 32768, [], 10.1)
    slo.observe_async(20.5, 32768, [], 20.0)
    assert slo.step_s == pytest.approx(0.5 + 0.5 * 0.875**3)


@pytest.mark.parametrize("stale", [True, False])
def test_slo_and_mooncake_keep_the_same_stale_fence(producer, stale):
    engine, _ = producer
    req = add(engine, "a", 128)
    batch = engine.schedule()
    batch.kv_connector_metadata = NS(hcu_pd_step=9)
    owner = NS(uses_prefill_handoff=lambda r: True, publish_prefill_handoffs=Mock())
    engine.connector = NS(connector_scheduler=owner)
    if stale:
        req.num_stale_output_tokens = 128

    def update(self, output, model_output):
        req.num_stale_output_tokens = req.num_in_flight_tokens = 0
        req.append_output_token_ids(19)
        return {}

    with patch.object(sched.AsyncScheduler, "update_from_output", update):
        engine.update_from_output(batch, None)
    owner.publish_prefill_handoffs.assert_called_once_with(9, set() if stale else {"a"})
    assert engine._spf_slo.stats["samples"] == int(not stale)
