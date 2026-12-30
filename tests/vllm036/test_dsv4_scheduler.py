# SPDX-License-Identifier: Apache-2.0
"""DP-local budget transitions for V4 Flash without loading weights."""
import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from hcu_vllm_das.dsv4_scheduler import DSV4DecodeScheduler
from test_dsv4_decode import decode_config


def make_scheduler():
    scheduler = object.__new__(DSV4DecodeScheduler)
    scheduler.num_spec_tokens = 5
    scheduler.scheduler_config = SimpleNamespace(
        long_prefill_token_threshold=512, enable_chunked_prefill=True,
        max_num_batched_tokens=8192, max_num_seqs=64)
    scheduler.max_num_scheduled_tokens = 8192
    scheduler.adaptive_long_prefill_threshold = True
    scheduler._inflight_prefills = set()
    scheduler.waiting = []
    return scheduler


def test_burst_and_drain(monkeypatch):
    scheduler = make_scheduler()
    # (running, waiting, still prefilling, use small budget)
    steps = [(0, 0, 0, False), (0, 1, 0, True), (1, 1, 1, True),
             (2, 1, 2, False), (8, 0, 8, False), (8, 0, 2, True),
             (8, 0, 0, False), (8, 1, 0, True), (9, 2, 1, False),
             (2, 0, 0, False), (0, 0, 0, False)]

    def schedule(self, throttle_prefills):
        return (self.max_num_scheduled_tokens,
                self.adaptive_long_prefill_threshold, throttle_prefills)

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    for i, (running, waiting, chunks, small) in enumerate(steps):
        scheduler.get_request_counts = lambda r=running, w=waiting: (r, w)
        scheduler._inflight_prefills = [SimpleNamespace(sampling_params=None)] * chunks
        scheduler.waiting = [SimpleNamespace(sampling_params=None)] * waiting
        throttle = i % 2 == 0
        assert scheduler.schedule(throttle) == (
            1024 if small else 8192, not small, throttle)
        assert scheduler.max_num_scheduled_tokens == 8192
        assert scheduler.adaptive_long_prefill_threshold


def test_lower_budget_and_failure(monkeypatch):
    scheduler = make_scheduler()
    scheduler.get_request_counts = lambda: (1, 1)
    scheduler.max_num_scheduled_tokens = 768

    def fail(self, throttle_prefills):
        assert self.max_num_scheduled_tokens == 768
        assert not self.adaptive_long_prefill_threshold
        raise RuntimeError("failed step")

    monkeypatch.setattr(AsyncScheduler, "schedule", fail)
    with pytest.raises(RuntimeError, match="failed step"):
        scheduler.schedule()
    assert scheduler.max_num_scheduled_tokens == 768
    assert scheduler.adaptive_long_prefill_threshold


def test_auto_ll_capacity():
    from hcu_vllm_das.dsv4_decode import ll_capacity

    assert ll_capacity(8192) == 384
    assert ll_capacity(8192, {"dsv4_ll_capacity": 1024}) == 1024
    assert ll_capacity(512, {"dsv4_ll_capacity": 1024}) == 512
    for invalid in (0, 2048, True, "1024"):
        with pytest.raises(ValueError, match="dsv4_ll_capacity"):
            ll_capacity(8192, {"dsv4_ll_capacity": invalid})


def test_single_client_stale_load():
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from hcu_vllm_das.dsv4_decode import _single_client_route

    client = object.__new__(DPLBAsyncMPClient)
    client.vllm_config = decode_config()
    client.vllm_config.cache_config.block_size = 4
    client.vllm_config.cache_config.effective_attention_block_size = 256
    client.client_count = 1
    client.core_engines = list(range(8))
    client.reqs_in_flight = {}
    client.engine_inflight = Counter()
    client.streaming_reqs = set()
    client.eng_start_index = 0
    stale = [[0, 0, 0.0] for _ in range(8)]
    stale[6][1] = 2
    client.lb_engines = stale
    route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)

    def request(i, rank=None):
        return SimpleNamespace(request_id=str(i), data_parallel_rank=rank,
                               pooling_params=None, resumable=False)

    for i in range(16):
        assert route(client, request(i)) == i % 8
        assert client.lb_engines is stale
    assert list(client.engine_inflight.values()) == [2] * 8
    assert route(client, request(16, 3)) == 3
    assert route(client, request(16)) == 3
    assert client.engine_inflight[3] == 3

    # The very same wrapper must respect the coordinator on a non-target model.
    client.vllm_config = decode_config()
    client.vllm_config.model_config.hf_config.model_type = "other"
    client.lb_engines = [[0, 1, 0.0]] + [[0, 0, 0.0] for _ in range(7)]
    client.reqs_in_flight.clear()
    client.engine_inflight.clear()
    assert route(client, request(17)) == 1


@pytest.mark.parametrize("clients,usage", [(1, 0.8), (2, 0.0), (1, 0.0)])
def test_dp_snapshot_restored(clients, usage):
    from hcu_vllm_das.dsv4_decode import _single_client_route

    snapshot = [[1, 0, usage] for _ in range(8)]
    client = SimpleNamespace(vllm_config=decode_config(), client_count=clients,
                             lb_engines=snapshot,
                             core_engines=list(range(8)), reqs_in_flight={})
    request = SimpleNamespace(request_id="r", data_parallel_rank=None, resumable=False)

    def fail(client, request):
        assert (client.lb_engines is snapshot) == (clients != 1 or usage > 0.5)
        raise RuntimeError("failed route")

    with pytest.raises(RuntimeError, match="failed route"):
        _single_client_route(fail)(client, request)
    assert client.lb_engines is snapshot


def make_frontend():
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.output_processor import OutputProcessor
    from hcu_vllm_das.dsv4_decode import _align_idle_burst

    cfg = decode_config()
    cfg.parallel_config.enable_fault_tolerance = False
    cfg.additional_config = {"dsv4_decode_grace_ms": 10000}
    cfg.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=None, max_num_queued_tokens=None, max_num_seqs=64,
        max_num_batched_tokens=8192, long_prefill_token_threshold=512,
        enable_chunked_prefill=True, long_prefill_token_threshold_adaptive=True,
        scheduler_cls="hcu_vllm_das.dsv4_scheduler.DSV4DecodeScheduler")
    client = SimpleNamespace(vllm_config=cfg, client_count=1, core_engines=list(range(8)),
                             reqs_in_flight={}, engine_inflight=Counter(),
                             lb_engines=[[0, 0, 0.0] for _ in range(8)],
                             add_request_async=AsyncMock(), abort_requests_async=AsyncMock())
    engine = SimpleNamespace(engine_core=client, vllm_config=cfg, log_requests=False,
                             _dp_lora_manager=SimpleNamespace(ensure_loaded=AsyncMock()),
                             scheduler_config=cfg.scheduler_config, admission_stats=None,
                             logger_manager=None, output_processor=OutputProcessor(None, collect_stats=False))
    for name in ("check_admission", "_record_admission_rejection", "get_num_unfinished_requests",
                 "get_num_queued_tokens", "abort"):
        setattr(engine, name, getattr(AsyncLLM, name).__get__(engine))
    engine.add = _align_idle_burst(AsyncLLM._add_request).__get__(engine)
    return engine


def make_request(i, tokens=16384, rank=None):
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.output_processor import RequestOutputCollector

    params = SamplingParams(max_tokens=1024, detokenize=False)
    req = EngineCoreRequest(request_id=f"int{i}", external_req_id=f"ext{i}",
                            prompt_token_ids=np.ones(tokens, dtype=np.int32), mm_features=None,
                            sampling_params=params, pooling_params=None,
                            arrival_time=0., lora_request=None, cache_salt=None,
                            data_parallel_rank=rank)
    return req, None, None, 0, RequestOutputCollector(params.output_kind, req.request_id)


@pytest.mark.parametrize("internal", [False, True])
def test_abort_during_decode_guard(internal):
    from vllm.v1.engine.async_llm import MaxQueuedTokensError, QueueOverflowError

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        processor = engine.output_processor
        processor.add_request(*make_request(8, 1))
        processor.request_states["int8"].is_prefilling = False
        client.reqs_in_flight["int8"] = 0
        wave = [make_request(i) for i in range(8)]
        pending = [asyncio.create_task(engine.add(*args)) for args in wave]
        await asyncio.sleep(0)
        assert engine.get_num_unfinished_requests() == 9
        assert engine.get_num_queued_tokens() == 8 * 16384
        engine.scheduler_config.max_num_queued_reqs = 9
        with pytest.raises(QueueOverflowError):
            await engine.add(*make_request(9))
        engine.scheduler_config.max_num_queued_tokens = 8 * 16384
        engine.scheduler_config.max_num_queued_reqs = None
        with pytest.raises(MaxQueuedTokensError):
            await engine.add(*make_request(9))

        await engine.abort("int0" if internal else "ext0", internal=internal)
        await asyncio.wait_for(pending[0], 0.5)
        assert (await asyncio.wait_for(wave[0][-1].get(), 0.5)).finished
        client.abort_requests_async.assert_awaited_once_with(["int0"])
        assert engine.get_num_unfinished_requests() == 8
        assert engine.get_num_queued_tokens() == 7 * 16384
        assert "ext0" not in processor.external_req_ids
        assert "int0" not in processor.request_states
        client.reqs_in_flight.clear()
        await asyncio.wait_for(asyncio.gather(*pending), 1)
        sent = [call.args[0].request_id for call in client.add_request_async.await_args_list]
        assert sorted(sent) == [f"int{i}" for i in range(1, 8)]
        assert engine._dsv4_idle_burst is None

    asyncio.run(check())


def test_idle_short_burst_and_cancellation():
    async def check():
        engine = make_frontend()
        client = engine.engine_core
        pending = [asyncio.create_task(engine.add(*make_request(i, 4096))) for i in range(3)]
        await asyncio.sleep(0)
        client.add_request_async.assert_not_awaited()
        pending[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending[1]
        assert engine.get_num_unfinished_requests() == 2
        assert engine.get_num_queued_tokens() == 8192
        await engine.add(*make_request(3, rank=2))
        await asyncio.gather(pending[0], pending[2])
        sent = [call.args[0].request_id for call in client.add_request_async.await_args_list]
        assert sent == ["int3", "int0", "int2"]
        assert engine._dsv4_idle_burst is None

    asyncio.run(check())


def test_engine_failure_during_wait():
    async def check():
        engine = make_frontend()
        args = make_request(0)
        pending = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        engine.output_processor.propagate_error(RuntimeError("engine failed"))
        await asyncio.wait_for(pending, 0.5)
        with pytest.raises(RuntimeError, match="engine failed"):
            await args[-1].get()
        engine.engine_core.add_request_async.assert_not_awaited()
        assert not engine.get_num_unfinished_requests()
        assert not engine.get_num_queued_tokens()

    asyncio.run(check())


@pytest.mark.parametrize("abort_first", [False, True])
@pytest.mark.parametrize("path", ["idle", "live", "rank", "priority", "stream"])
def test_dispatch_failure_releases_admission_and_rank(abort_first, path):
    async def check():
        engine = make_frontend()
        client = engine.engine_core

        async def fail(request):
            client.reqs_in_flight[request.request_id] = 0
            client.engine_inflight[0] += 1
            if abort_first:
                await engine.abort(request.external_req_id)
            raise RuntimeError("send failed")

        args = make_request(0, 4096, rank=2 if path == "rank" else None)
        args[0].priority = int(path == "priority")
        args[0].resumable = path == "stream"
        if path == "live":
            client.reqs_in_flight["resident"] = 3
        client.add_request_async.side_effect = fail
        bind_dispatch(client)
        with pytest.raises(RuntimeError, match="send failed"):
            await engine.add(*args)
        if path == "live":
            assert client.reqs_in_flight.pop("resident") == 3
        assert not engine.get_num_unfinished_requests()
        assert not engine.get_num_queued_tokens()
        assert not engine.output_processor.external_req_ids
        assert not client.reqs_in_flight and not client.engine_inflight[0]
        client.abort_requests_async.assert_awaited_once_with(["int0"])

    asyncio.run(check())


@pytest.mark.parametrize("other", ["model", "dspark", "transfer", "external", "clients"])
def test_other_instances_keep_native_frontend(other):
    from hcu_vllm_das.dsv4_decode import _single_client_route

    async def check():
        engine = make_frontend()
        cfg, client = engine.vllm_config, engine.engine_core
        if other == "model":
            cfg.model_config.hf_config.model_type = "other"
        elif other == "dspark":
            cfg.speculative_config = None
        elif other == "clients":
            client.client_count = 2
        elif other == "transfer":
            cfg.kv_transfer_config = SimpleNamespace(kv_connector="NixlConnector")
        else:
            cfg.kv_transfer_config = SimpleNamespace(kv_connector="DecodeBenchConnector",
                                                     kv_connector_module_path="external")
        snapshot = client.lb_engines = [[0, 1, 0.0]] + [[0, 0, 0.0] for _ in range(7)]
        route = _single_client_route(lambda client, request: client.lb_engines)
        args = make_request(0)
        assert route(client, args[0]) is snapshot
        await engine.add(*args)
        assert not hasattr(engine, "_dsv4_idle_burst")
        client.add_request_async.assert_awaited_once_with(args[0])

    asyncio.run(check())


def test_idle_burst_shared_deadline(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _IdleBurst

    timers = []
    loop = SimpleNamespace(time=lambda: 1.0,
                           call_later=lambda *args: timers.append(args),
                           call_at=lambda *args: timers.append(args))
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    for count in (1, 2, 3, 16):
        engine = make_frontend()
        burst = engine._dsv4_idle_burst = _IdleBurst(engine)
        burst.count = count
        delay, check = timers.pop()
        assert delay == 0.012
        check()
        if count > 2:
            assert not burst.ready.is_set()
            deadline, release = timers.pop()
            assert deadline == 1.06
            release()
        assert burst.ready.is_set() and engine._dsv4_idle_burst is None
        assert not timers


def test_live_decode_guard(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _new_burst

    now, timers = [0.0], []
    loop = SimpleNamespace(time=lambda: now[0],
                           call_later=lambda *args: timers.append(args),
                           call_at=lambda *args: timers.append(args))
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    active = {"old": 1}
    state = SimpleNamespace(is_prefilling=True, streaming_input=False,
                            max_tokens_param=1100,
                            detokenizer=SimpleNamespace(num_output_tokens=lambda: 100))
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(reqs_in_flight=active),
        output_processor=SimpleNamespace(request_states={"old": state}),
        vllm_config=SimpleNamespace(additional_config={"dsv4_decode_grace_ms": 10000}))
    assert _new_burst(engine, 51200) is None
    state.is_prefilling = False
    assert _new_burst(engine, 4096) is None
    state.max_tokens_param = 10000
    assert _new_burst(engine, 51200) is None
    state.max_tokens_param = 1100
    for grace in (1, 50):
        engine.vllm_config.additional_config["dsv4_decode_grace_ms"] = grace
        now[0] = 0.
        burst = engine._dsv4_idle_burst = _new_burst(engine, 16384)
        burst.count, burst.tokens = 8, 8 * 16384
        when, check = timers.pop()
        assert when == grace / 1000
        now[0] = when
        check()
        assert burst.ready.is_set() and not timers
    engine.vllm_config.additional_config["dsv4_decode_grace_ms"] = 10000
    for reason in ("drained", "deadline", "small", "cancelled"):
        now[0] = 0.
        active.clear()
        active["old"] = 1
        burst = engine._dsv4_idle_burst = _new_burst(engine, 51200)
        burst.tokens = 8 * 51200
        burst.count = 4 if reason == "small" else 8
        when, check = timers.pop()
        assert when == 0.060
        now[0] = when
        check()
        if reason != "small":
            assert not burst.ready.is_set()
            interval, poll = timers.pop()
            assert interval == 0.020
            if reason == "drained":
                active.clear()
                active["replacement"] = 1
            elif reason == "cancelled":
                burst.count = 0
            else:
                now[0] = 10.
            poll()
        assert burst.ready.is_set() and engine._dsv4_idle_burst is None
        assert not timers


@pytest.mark.parametrize("value", [True, -1, 10001, 10.1, "100"])
def test_grace_validated_for_pure_ll(value):
    from hcu_vllm_das.dsv4_decode import validate

    cfg = decode_config()
    cfg.additional_config = {"dsv4_decode_grace_ms": value}
    with pytest.raises(ValueError, match="grace_ms"):
        validate(cfg)


def test_balanced_config_limits():
    from hcu_vllm_das.dsv4_decode import use_auto

    cfg = SimpleNamespace(additional_config={"dsv4_all2all_backend": "deepep_auto"},
                          parallel_config=SimpleNamespace(expert_placement_strategy="linear"),
                          model_config=SimpleNamespace(enforce_eager=True),
                          scheduler_config=SimpleNamespace(max_num_seqs=64), kv_transfer_config=None)
    for value in (True, -1, 10001, 10.1):
        cfg.additional_config["dsv4_decode_grace_ms"] = value
        with pytest.raises(ValueError, match="grace_ms"):
            use_auto(cfg)
    cfg.additional_config["dsv4_decode_grace_ms"] = 10000
    assert use_auto(cfg)
    for value in (True, 128, 1024, 512.0):
        cfg.additional_config["dsv4_decode_block_k"] = value
        with pytest.raises(ValueError, match="block_k"):
            use_auto(cfg)
    cfg.additional_config["dsv4_decode_block_k"] = 512
    assert use_auto(cfg)
    cfg.additional_config["dsv4_fp8_dispatch"] = "false"
    with pytest.raises(ValueError, match="dsv4_fp8_dispatch"):
        use_auto(cfg)


@pytest.mark.parametrize("count,shortest,longest,fill", [
    (1, 16384, 16384, True), (4, 3072, 4096, True), (8, 4096, 4096, True),
    (9, 4096, 4096, False), (16, 51200, 51200, True), (24, 51200, 51200, True),
    (8, 4096, 16384, False), (16, 4096, 4097, False), (8, 1024, 1024, False),
])
def test_idle_prefill_scope(count, shortest, longest, fill):
    from hcu_vllm_das.dsv4_decode import _idle_rank_depth

    engine = make_frontend()
    assert not _idle_rank_depth(engine, count, shortest, longest)  # Pure LL
    cfg = engine.vllm_config
    cfg.additional_config["dsv4_all2all_backend"] = "deepep_auto"
    expected = max(1, count // 8) if fill else 0
    assert _idle_rank_depth(engine, count, shortest, longest) == expected
    engine.engine_core.reqs_in_flight["resident"] = 0
    assert not _idle_rank_depth(engine, count, shortest, longest)
    engine.engine_core.reqs_in_flight.clear()
    cfg.kv_transfer_config = SimpleNamespace(kv_connector="DecodeBenchConnector")
    assert not _idle_rank_depth(engine, count, shortest, longest)


def bind_dispatch(client):
    from hcu_vllm_das.dsv4_decode import _send_with_idle_depth

    sent = client.add_request_async

    async def send(self, request):
        await sent(request)

    client.add_request_async = _send_with_idle_depth(send).__get__(client)
    return sent


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
@pytest.mark.parametrize("released", [False, True])
def test_pause_with_frontend_pending(mode, released):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = AsyncMock()
        client.resume_scheduler_async = AsyncMock()
        pause = _pause_bursts(AsyncLLM.pause_generation)
        resume = _resume_bursts(AsyncLLM.resume_generation)
        args = make_request(1, 51200)
        task = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        burst = engine._dsv4_idle_burst
        if released:
            burst._release()  # Waiters have not resumed yet.

        async def barrier(**kwargs):
            assert kwargs == {"mode": mode, "clear_cache": False}
            if mode == "wait":
                assert client.add_request_async.await_count == 1
                assert not engine._dsv4_pending
            if mode == "abort":
                assert not engine.get_num_unfinished_requests()
                assert not engine.get_num_queued_tokens()
                client.add_request_async.assert_not_awaited()

        client.pause_generation_async.side_effect = barrier
        await asyncio.wait_for(pause(engine, mode=mode, clear_cache=False), 1)
        if mode != "keep":
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(2, 1))
        if mode == "abort":
            assert (await asyncio.wait_for(args[-1].get(), 0.5)).finished
        if mode == "keep":
            assert engine.output_processor.has_request("int1")
            await engine.add(*make_request(2, 1))
        await resume(engine)
        await asyncio.wait_for(task, 1)
        assert not engine._dsv4_pending
        sent = [call.args[0].request_id for call in client.add_request_async.await_args_list]
        assert sorted(sent) == {"abort": [], "wait": ["int1"], "keep": ["int1", "int2"]}[mode]
        # A scheduled callback for the paused wave must not detach its successor.
        next_add = asyncio.create_task(engine.add(*make_request(3, 4096)))
        await asyncio.sleep(0)
        successor = engine._dsv4_idle_burst
        assert successor is not None and successor is not burst
        burst._release()
        assert engine._dsv4_idle_burst is successor
        await next_add

    asyncio.run(check())


def test_failed_pause_restores_admission():
    from hcu_vllm_das.dsv4_decode import _pause_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        engine.engine_core.pause_generation_async = AsyncMock(side_effect=RuntimeError("pause failed"))
        engine.engine_core.call_utility_all_async = AsyncMock(return_value=["running"] * 8)
        with pytest.raises(RuntimeError, match="pause failed"):
            await _pause_bursts(AsyncLLM.pause_generation)(engine, clear_cache=False)
        await engine.add(*make_request(1, 1))
        engine.engine_core.add_request_async.assert_awaited_once()

    asyncio.run(check())


@pytest.mark.parametrize("path", ["live", "rank", "priority", "fanout", "stream"])
@pytest.mark.parametrize("depth", [1, 4])
def test_external_depth_never_reaches_scheduler(monkeypatch, path, depth):
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        sent = bind_dispatch(client)
        args = make_request(0, 4096, rank=2 if path == "rank" else None)
        request = args[0]
        request.priority = int(path == "priority")
        request.resumable = path == "stream"
        from hcu_vllm_das.dsv4_decode import _IDLE_EPOCH, _IDLE_WINDOW
        original = {_IDLE_PREFILL: depth, _IDLE_EPOCH: 99, _IDLE_WINDOW: [1, 51200], "keep": 42}
        request.sampling_params.extra_args = original.copy()
        if path == "live":
            client.reqs_in_flight["other"] = 1
        if path == "fanout":
            # AsyncLLM submits n>1 children directly to the DP client.
            await client.add_request_async(request)
        else:
            await engine.add(*args)
        assert request.sampling_params.extra_args == original
        wire = MsgpackEncoder().encode(sent.await_args.args[0])
        decoded = MsgpackDecoder(EngineCoreRequest).decode(wire)
        assert decoded.sampling_params.extra_args == {"keep": 42}
        return Request.from_engine_core_request(decoded, block_hasher=None)

    scheduler = make_scheduler()
    scheduler.waiting = [asyncio.run(check())]
    scheduler.get_request_counts = lambda: (0, 1)
    monkeypatch.setattr(AsyncScheduler, "schedule",
                        lambda self, throttle: self.max_num_scheduled_tokens)
    assert scheduler.schedule() == 1024


@pytest.mark.parametrize("depth", [1, 4])
def test_preempted_request_ignores_idle_wave(monkeypatch, depth):
    from unittest.mock import Mock
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue
    from vllm.v1.request import Request, RequestStatus

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    req = Request.from_engine_core_request(make_request(0)[0], block_hasher=None)
    req.sampling_params.extra_args = {_IDLE_PREFILL: depth}
    req.status = RequestStatus.RUNNING
    scheduler = make_scheduler()
    scheduler.aux_output_connector = None
    scheduler._free_request_blocks = Mock()
    scheduler.encoder_cache_manager = Mock()
    scheduler._pending_encoder_input_ids = {}
    scheduler.collect_stats = False
    scheduler.waiting = FCFSRequestQueue()
    scheduler.async_kv_waiting = FCFSRequestQueue()
    scheduler.reset_preempted_req_ids = set()
    scheduler.running = []
    scheduler.kv_holding_waiting = []
    scheduler._preempt_request(req, 1.)
    assert req.num_preemptions == 1
    monkeypatch.setattr(AsyncScheduler, "schedule",
                        lambda self, throttle: self.max_num_scheduled_tokens)
    assert scheduler.schedule() == 1024
    scheduler.waiting.pop_request()
    scheduler.running = [req]
    scheduler._inflight_prefills = {req}
    assert scheduler.schedule() == 1024


def test_idle_wave_hint_and_local_drain(monkeypatch):
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config["dsv4_all2all_backend"] = "deepep_auto"
        engine.vllm_config.cache_config.block_size = 4
        engine.vllm_config.cache_config.effective_attention_block_size = 256
        transport = bind_dispatch(engine.engine_core)
        args = [make_request(i, 4096) for i in range(8)]
        for req, *_ in args:
            req.sampling_params.extra_args = {"keep": True}
        await asyncio.gather(*(engine.add(*a) for a in args))
        sent = [call.args[0] for call in transport.await_args_list]
        assert len(sent) == 8
        assert all(req.sampling_params.extra_args == {"keep": True} for req, *_ in args)
        assert all(req.sampling_params.extra_args == {"keep": True, _IDLE_PREFILL: 1}
                   for req in sent)
        wire = MsgpackEncoder().encode(sent[0])
        decoded = MsgpackDecoder(EngineCoreRequest).decode(wire)
        return Request.from_engine_core_request(decoded, block_hasher=None)

    req = asyncio.run(check())
    scheduler = make_scheduler()
    monkeypatch.setattr(AsyncScheduler, "schedule",
                        lambda self, throttle: self.max_num_scheduled_tokens)
    scheduler.waiting = [req]
    scheduler.get_request_counts = lambda: (0, 1)
    assert scheduler.schedule() == 8192
    scheduler.waiting = []
    scheduler._inflight_prefills = {req}
    scheduler.get_request_counts = lambda: (1, 0)
    assert scheduler.schedule() == 1024  # The original hint has been spent.
    scheduler.get_request_counts = lambda: (2, 0)
    assert scheduler.schedule() == 1024  # A decoder has joined on this rank.
    scheduler.waiting = [SimpleNamespace(sampling_params=None)]
    scheduler.get_request_counts = lambda: (1, 1)
    assert scheduler.schedule() == 1024  # Later arrival, no global idle hint.

    # The rank expects two requests, but Core polls after the first ADD.
    req.sampling_params.extra_args[_IDLE_PREFILL] = 2
    scheduler.get_request_counts = lambda: (1, 0)
    scheduler.waiting = []
    assert scheduler.schedule() == 1024
    scheduler.waiting = [SimpleNamespace(sampling_params=req.sampling_params, num_preemptions=0)]
    scheduler.get_request_counts = lambda: (1, 1)
    assert scheduler.schedule() == 1024  # Late peer cannot refresh an old hint.
    scheduler._inflight_prefills.clear()
    scheduler.waiting.append(req)
    scheduler.get_request_counts = lambda: (0, 2)
    assert scheduler.schedule() == 8192


@pytest.mark.parametrize("block,effective,enabled", [
    (256, None, True), (4, 256, True), (4, None, False), (256, 128, False),
])
def test_frontend_cache_handshake(block, effective, enabled):
    from hcu_vllm_das.dsv4_decode import _supports_local_dp, validate

    engine = make_frontend()
    cfg = engine.vllm_config
    cfg.cache_config.block_size = block
    cfg.cache_config.effective_attention_block_size = effective
    assert _supports_local_dp(engine.engine_core) is enabled
    if block != 256:
        with pytest.raises(ValueError, match="block 256"):
            validate(cfg)


def test_idle_long_prompt_waits_for_peers_with_fixed_limit(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _IdleBurst

    now, timers = [0.0], []
    engine = make_frontend()
    engine.vllm_config.additional_config["dsv4_all2all_backend"] = "deepep_auto"
    loop = SimpleNamespace(time=lambda: now[0],
                           call_later=lambda *args: timers.append(args),
                           call_at=lambda *args: timers.append(args))
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    burst = engine._dsv4_idle_burst = _IdleBurst(engine)
    burst.count = 2
    burst.shortest = burst.longest = 16384
    now[0], check = timers.pop()
    assert now[0] == 0.012
    check()
    assert not burst.ready.is_set()
    for arrival in (0.10, 0.20, 0.30, 0.40, 0.50):
        burst.count += 1
        burst.last_arrival = arrival
        now[0], check = timers.pop()
        assert not burst.ready.is_set()
        check()
    now[0], check = timers.pop()
    assert now[0] == 0.600
    check()
    assert burst.ready.is_set() and burst.rank_depth and not timers


def test_wide_idle_batch_polls_only_once(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    scheduler = make_scheduler()
    monkeypatch.setattr(AsyncScheduler, "schedule",
                        lambda self, throttle: self.max_num_scheduled_tokens)
    params = SimpleNamespace(extra_args={_IDLE_PREFILL: 4})
    req = SimpleNamespace(sampling_params=params, num_preemptions=0)
    scheduler.get_request_counts = lambda: (0, len(scheduler.waiting))
    scheduler.waiting = [req] * 3
    assert scheduler.schedule() == 0
    assert scheduler.max_num_scheduled_tokens == 8192
    assert scheduler.schedule() == 8192  # Cancelled fourth ADD cannot block progress.
    scheduler.waiting = [req]
    assert scheduler.schedule() == 0
    scheduler.waiting = [req] * 4
    assert scheduler.schedule() == 8192
    scheduler.get_request_counts = lambda: (1, 1)
    scheduler.waiting = [req]
    assert scheduler.schedule() == 1024


def test_scheduler_without_frontend_ignores_depth(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL

    monkeypatch.delenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", raising=False)
    scheduler = make_scheduler()
    scheduler.get_request_counts = lambda: (0, 1)
    monkeypatch.setattr(AsyncScheduler, "schedule",
                        lambda self, throttle: self.max_num_scheduled_tokens)
    for depth in (1, 4):
        params = SimpleNamespace(extra_args={_IDLE_PREFILL: depth})
        scheduler.waiting = [SimpleNamespace(sampling_params=params, num_preemptions=0)]
        assert scheduler.schedule() == 1024


def test_pause_wait_orders_blocked_add_before_core():
    from hcu_vllm_das.dsv4_decode import _pause_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        started, release = asyncio.Event(), asyncio.Event()
        pause = engine.engine_core.pause_generation_async = AsyncMock()
        engine.renderer = SimpleNamespace(clear_mm_cache_async=AsyncMock())

        async def send(request):
            started.set()
            await release.wait()

        engine.engine_core.add_request_async.side_effect = send
        bind_dispatch(engine.engine_core)
        request = asyncio.create_task(engine.add(*make_request(0)))
        await asyncio.sleep(0)
        barrier = asyncio.create_task(_pause_bursts(AsyncLLM.pause_generation)(engine, mode="wait"))
        await asyncio.wait_for(started.wait(), 1)
        pause.assert_not_awaited()
        release.set()
        await asyncio.wait_for(asyncio.gather(request, barrier), 1)
        pause.assert_awaited_once_with(mode="wait", clear_cache=True)
        assert not engine._dsv4_pending

    asyncio.run(check())


def test_parallel_sampling_send_failure_does_not_leak_rank():
    from hcu_vllm_das.dsv4_decode import _send_with_idle_depth, _single_client_route
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from vllm.exceptions import RetryableRequestError

    async def check():
        client = make_frontend().engine_core
        client.streaming_reqs = set()
        client.core_engines = [bytes([i]) for i in range(8)]
        client.lb_engines = [[0, 0, 0.0] for _ in range(8)]
        client.client_index = client.current_wave = client.eng_start_index = 0
        client._ensure_stats_update_task = lambda: None
        client.get_core_engine_for_request = _single_client_route(
            DPLBAsyncMPClient.get_core_engine_for_request).__get__(client)
        client._send_input = AsyncMock(side_effect=RuntimeError("transport failed"))
        send = _send_with_idle_depth(DPLBAsyncMPClient.add_request_async)
        req = make_request(1)[0]
        client._dsv4_pause_mode = "wait"
        with pytest.raises(RetryableRequestError):
            await send(client, req)
        client._send_input.assert_not_awaited()
        client._dsv4_pause_mode = None
        with pytest.raises(RuntimeError, match="transport failed"):
            await send(client, req)
        assert not client.reqs_in_flight and not sum(client.engine_inflight.values())
        client.abort_requests_async.assert_awaited_once_with([req.request_id])

    asyncio.run(check())


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
def test_wake_up_reopens_admission_only_when_fully_awake(mode):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        engine.renderer = SimpleNamespace(clear_mm_cache_async=AsyncMock())
        client.pause_generation_async = AsyncMock()
        client.release_kv_cache_memory_async = AsyncMock()
        client.wake_up_async = AsyncMock(side_effect=[False, RuntimeError("wake failed"), True])
        policy = "keep" if mode == "keep" else "reject"
        client.call_utility_all_async = AsyncMock(return_value=[policy] * 8)
        pause = _pause_bursts(AsyncLLM.pause_generation)
        wake = _resume_bursts(AsyncLLM.wake_up, wake_up=True)
        await pause(engine, mode=mode, clear_cache=False)
        await AsyncLLM.release_kv_cache_memory(engine)
        assert not await wake(engine, tags=["weights"])
        assert client._dsv4_pause_mode == mode
        with pytest.raises(RuntimeError, match="wake failed"):
            await wake(engine, ["kv_cache"])
        assert client._dsv4_pause_mode == mode
        if mode != "keep":
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(1, 32))
        assert await wake(engine, ["kv_cache"])
        assert client._dsv4_pause_mode is None
        await engine.add(*make_request(2, 32))
        client.add_request_async.assert_awaited_once()
        assert client.add_request_async.await_args.args[0].request_id == "int2"

    asyncio.run(check())


@pytest.mark.parametrize("wake_up", [True, False])
def test_stale_recovery_keeps_new_pause(wake_up):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = AsyncMock()
        pause = _pause_bursts(AsyncLLM.pause_generation)
        started, reply = asyncio.Event(), asyncio.Event()

        async def recover(*args):
            started.set()
            await reply.wait()
            return True if wake_up else None

        client.resume_scheduler_async = client.wake_up_async = recover
        await pause(engine, mode="wait", clear_cache=False)
        method = AsyncLLM.wake_up if wake_up else AsyncLLM.resume_generation
        recovery = asyncio.create_task(_resume_bursts(method, wake_up=wake_up)(engine))
        await started.wait()
        second = asyncio.create_task(pause(engine, mode="wait", clear_cache=False))
        await asyncio.sleep(0)
        assert client.pause_generation_async.await_count == 1
        reply.set()
        await asyncio.gather(recovery, second)
        assert client.pause_generation_async.await_count == 2
        with pytest.raises(RetryableRequestError):
            await engine.add(*make_request(3, 32))

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("survivor_first", [False, True])
@pytest.mark.parametrize("cancel_task", [False, True])
@pytest.mark.parametrize("length", [32, 4096])
def test_cancel_long_recomputes_deadline(monkeypatch, survivor_first, cancel_task, length):
    from unittest.mock import Mock

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_decode_grace_ms=0)
        loop = asyncio.get_running_loop()
        now = [0.]
        timers = []

        def arm(when, callback, *args, **kwargs):
            handle = Mock(_source_traceback=None)
            timers.append((when, callback, handle))
            return handle

        async def start(index, length):
            task = asyncio.create_task(engine.add(*make_request(index, length)))
            await asyncio.sleep(0)
            return task

        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now[0])
            clock.setattr(loop, "call_at", arm)
            long = await start(0, 51200)
            first = engine._dsv4_idle_burst
            now[0], check_burst, _ = timers.pop()
            assert now[0] == pytest.approx(.012)
            check_burst()
            deadline, stale, handle = timers.pop()
            assert deadline == pytest.approx(.300)
            now[0] = .030
            if survivor_first:
                survivor = await start(1, length)
            if cancel_task:
                long.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await long
            else:
                await engine.abort("ext0")
                await long
            if not survivor_first:
                assert engine._dsv4_idle_burst is None
                survivor = await start(1, length)
            handle.cancel.assert_called_once()
            current = engine._dsv4_idle_burst
            assert (current is first) == survivor_first
            assert current.shortest == current.longest == length
            assert current.count == 1 and current.tokens == length
            if not survivor_first:
                stale()  # Even a late callback cannot detach the next wave.
                assert engine._dsv4_idle_burst is current
            now[0], release, _ = timers.pop()
            assert now[0] == pytest.approx(.042)
            release()
            if length > 1024:
                # Keep only the surviving prompt's quiet period.
                assert not current.ready.is_set()
                now[0], release, _ = timers.pop()
                assert now[0] == pytest.approx(.090)
                release()
            assert current.ready.is_set()
        await asyncio.wait_for(survivor, 1)
        assert engine._dsv4_idle_burst is None
        engine.engine_core.add_request_async.assert_awaited_once()
        assert engine.engine_core.add_request_async.await_args.args[0].request_id == "int1"

    asyncio.run(check())


@pytest.mark.parametrize("wake", [False, True])
@pytest.mark.parametrize("outcome", ["cancel", "error", "success"])
def test_overlapping_recovery_and_pause(wake, outcome):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        pause = _pause_bursts(AsyncLLM.pause_generation)
        recovered, reply = asyncio.Event(), asyncio.Event()
        clearing, proceed = asyncio.Event(), asyncio.Event()
        paused = False

        async def pause_core(**kwargs):
            nonlocal paused
            paused = True

        async def recover_core(*args):
            nonlocal paused
            paused = False
            recovered.set()
            await reply.wait()
            return True if wake else None

        async def clear():
            clearing.set()
            await proceed.wait()
            if outcome == "error":
                raise RuntimeError("renderer failed")

        engine.renderer = SimpleNamespace(clear_mm_cache_async=clear)
        client.pause_generation_async = pause_core
        client.wake_up_async = client.resume_scheduler_async = recover_core
        client.is_scheduler_paused_async = AsyncMock(side_effect=lambda: paused)
        await pause(engine, mode="wait", clear_cache=False)
        method = AsyncLLM.wake_up if wake else AsyncLLM.resume_generation
        recovery = asyncio.create_task(_resume_bursts(method, wake_up=wake)(engine))
        await recovered.wait()
        second = asyncio.create_task(pause(engine, mode="abort"))
        await clearing.wait()
        reply.set()
        await recovery
        assert client._dsv4_pause_mode == "abort"
        if outcome == "cancel":
            second.cancel()
        proceed.set()
        if outcome == "success":
            await second
            assert await AsyncLLM.is_paused(engine)
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(0, 32))
            client.add_request_async.assert_not_awaited()
        else:
            with pytest.raises(asyncio.CancelledError if outcome == "cancel" else RuntimeError):
                await second
            assert not await AsyncLLM.is_paused(engine)
            assert client._dsv4_pause_mode is None
            await engine.add(*make_request(0, 32))
            client.add_request_async.assert_awaited_once()

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
@pytest.mark.parametrize("released", [False, True])
def test_sleep_orders_pending_add_without_closing_admission(mode, released):
    from hcu_vllm_das.dsv4_decode import _sleep_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        calls = []

        async def send(req, **kwargs):
            calls.append(req.request_id)
            client.reqs_in_flight[req.request_id] = 0
            client.engine_inflight[0] += 1

        async def sleep_core(level, policy):
            assert (level, policy) == (0, mode)
            calls.append("sleep")

        client.add_request_async.side_effect = send
        client.sleep_async = sleep_core
        args = make_request(0, 51200)
        task = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        assert "int0" in engine._dsv4_pending
        if released:
            engine._dsv4_idle_burst._release()
        await _sleep_bursts(AsyncLLM.sleep)(engine, 0, mode=mode)
        if mode == "keep" and not released:
            engine._dsv4_idle_burst._release()
        await task
        # Check Core order, independently of when the caller resumes.
        assert calls == {"wait": ["int0", "sleep"], "abort": ["sleep"],
                         "keep": ["sleep", "int0"]}[mode]
        assert not engine._dsv4_pending
        if mode == "abort":
            assert (await args[-1].get()).finished
            assert not engine.get_num_unfinished_requests()
            assert not client.reqs_in_flight and not client.engine_inflight[0]
        else:
            assert not args[-1].ready.is_set()
            assert client.reqs_in_flight == {"int0": 0}
            assert client.engine_inflight[0] == 1
        # Unlike pause_generation, sleep permits new submissions before wake.
        await engine.add(*make_request(1, 32))
        assert calls[-1] == "int1"

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("mode", ["abort", "wait"])
def test_sleep_waits_for_charged_send(mode):
    from hcu_vllm_das.dsv4_decode import _sleep_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        started, release = asyncio.Event(), asyncio.Event()
        sleep = client.sleep_async = AsyncMock()
        engine.renderer = SimpleNamespace(clear_mm_cache_async=AsyncMock())

        async def send(req, **kwargs):
            client.reqs_in_flight[req.request_id] = 0
            started.set()
            await release.wait()

        client.add_request_async.side_effect = send
        args = make_request(0, 51200)
        task = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        engine._dsv4_idle_burst._release()
        await started.wait()
        barrier = asyncio.create_task(_sleep_bursts(AsyncLLM.sleep)(engine, mode=mode))
        await asyncio.sleep(0)
        sleep.assert_not_awaited()
        assert not args[-1].ready.is_set()  # Core owns this ADD.
        release.set()
        await asyncio.gather(task, barrier)
        sleep.assert_awaited_once_with(1, mode)

    asyncio.run(asyncio.wait_for(check(), 2))


def test_sleep_wait_does_not_drain_later_admissions():
    from hcu_vllm_das.dsv4_decode import _sleep_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        started, release = asyncio.Event(), asyncio.Event()
        sleep = engine.engine_core.sleep_async = AsyncMock()

        async def send(req, **kwargs):
            if req.request_id == "int0":
                started.set()
                await release.wait()

        engine.engine_core.add_request_async.side_effect = send
        first = asyncio.create_task(engine.add(*make_request(0)))
        await asyncio.sleep(0)
        barrier = asyncio.create_task(_sleep_bursts(AsyncLLM.sleep)(engine, level=0, mode="wait"))
        await started.wait()
        later = asyncio.create_task(engine.add(*make_request(1, 51200)))
        await asyncio.sleep(0)
        assert set(engine._dsv4_pending) == {"int0", "int1"}
        release.set()
        await asyncio.gather(first, barrier)
        sleep.assert_awaited_once_with(0, "wait")
        assert set(engine._dsv4_pending) == {"int1"}
        engine._dsv4_idle_burst._release()
        await later

    asyncio.run(asyncio.wait_for(check(), 2))


def test_non_target_sleep_does_not_touch_pending():
    from hcu_vllm_das.dsv4_decode import _sleep_bursts

    async def check():
        engine = make_frontend()
        engine.engine_core.client_count = 2
        engine._dsv4_pending = {"int0": object()}
        sleep = AsyncMock()
        await _sleep_bursts(sleep)(engine, 2, "abort")
        sleep.assert_awaited_once_with(engine, 2, "abort")
        assert "int0" in engine._dsv4_pending

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("operation", ["resume", "wake", "partial", "error"])
def test_cancel_recovery_after_dispatch(operation):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        applied, reply, done = asyncio.Event(), asyncio.Event(), asyncio.Event()
        rejected = [True] * 8
        client.pause_generation_async = AsyncMock()
        await _pause_bursts(AsyncLLM.pause_generation)(engine, mode="wait", clear_cache=False)

        async def rpc(*args):
            if operation in ("resume", "wake"):
                rejected[:] = [False] * 8
            applied.set()
            try:
                await reply.wait()
                if operation == "error":
                    raise RuntimeError("RPC failed")
                return operation == "wake"
            finally:
                done.set()

        client.wake_up_async = client.resume_scheduler_async = rpc
        client.call_utility_all_async = AsyncMock(return_value=["reject"] * 8)
        wake = operation != "resume"
        method = AsyncLLM.wake_up if wake else AsyncLLM.resume_generation
        recover = _resume_bursts(method, wake_up=wake)
        task = asyncio.create_task(recover(engine, ["kv_cache"]) if wake else recover(engine))
        await applied.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client._dsv4_pause_mode == "wait"
        assert not done.is_set()  # Caller cancellation did not cancel the RPC.
        reply.set()
        await done.wait()
        await asyncio.sleep(0)
        if any(rejected):
            assert client._dsv4_pause_mode == "wait"
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(0, 32))
            client.add_request_async.assert_not_awaited()
        else:
            assert client._dsv4_pause_mode is None
            await engine.add(*make_request(0, 32))
            client.add_request_async.assert_awaited_once()

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("first", ["keep", "wait", "abort"])
@pytest.mark.parametrize("second", ["keep", "wait", "abort"])
def test_pause_order_follows_core_submission(first, second):
    from hcu_vllm_das.dsv4_decode import _pause_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        clearing, release = asyncio.Event(), asyncio.Event()
        modes = []
        rejected = [False] * 8

        async def clear():
            clearing.set()
            await release.wait()

        async def rpc(mode, clear_cache):
            modes.append(mode)
            rejected[:] = [mode != "keep"] * 8

        client.pause_generation_async = rpc
        engine.renderer = SimpleNamespace(clear_mm_cache_async=clear)
        pause = _pause_bursts(AsyncLLM.pause_generation)
        slow = asyncio.create_task(pause(engine, mode=first))
        await clearing.wait()
        await pause(engine, mode=second, clear_cache=False)
        assert modes == [second]
        release.set()
        await slow
        assert modes == [second, first]
        assert client._dsv4_pause_mode == modes[-1]
        if any(rejected):
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(0, 32))
            client.add_request_async.assert_not_awaited()
        else:
            await engine.add(*make_request(0, 32))
            client.add_request_async.assert_awaited_once()

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("mode", ["abort", "wait", "keep"])
@pytest.mark.parametrize("success", [True, False])
def test_cancel_pause_after_dispatch(mode, success):
    from hcu_vllm_das.dsv4_decode import _pause_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        pause = _pause_bursts(AsyncLLM.pause_generation)
        client.pause_generation_async = AsyncMock()
        await pause(engine, mode="abort", clear_cache=False)
        started, reply = asyncio.Event(), asyncio.Event()

        async def blocked(**kwargs):
            started.set()
            await reply.wait()
            if not success:
                raise RuntimeError("pause failed")

        client.pause_generation_async = blocked
        client.call_utility_all_async = AsyncMock(return_value=["reject"] * 8)
        caller = asyncio.create_task(pause(engine, mode=mode, clear_cache=False))
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert client._dsv4_pause_mode in ("abort", "wait")
        reply.set()
        async with client._dsv4_control.lock:
            assert client._dsv4_pause_mode == (mode if success else "abort")
        await asyncio.sleep(0)
        assert client._dsv4_control.task is None

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("cancel_queued", [True, False])
def test_cancelled_resume_serializes_next_pause(cancel_queued):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        started, reply = asyncio.Event(), asyncio.Event()
        pause = _pause_bursts(AsyncLLM.pause_generation)
        client.pause_generation_async = AsyncMock()
        await pause(engine, mode="wait", clear_cache=False)

        async def resume():
            started.set()
            await reply.wait()

        client.resume_scheduler_async = resume
        caller = asyncio.create_task(_resume_bursts(AsyncLLM.resume_generation)(engine))
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        queued = asyncio.create_task(pause(engine, mode="abort", clear_cache=False))
        await asyncio.sleep(0)
        assert client._dsv4_pause_mode == "abort"
        assert client.pause_generation_async.await_count == 1
        if cancel_queued:
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            assert client._dsv4_pause_mode == "wait"
        reply.set()
        if not cancel_queued:
            await queued
        async with client._dsv4_control.lock:
            assert client._dsv4_pause_mode == (None if cancel_queued else "abort")
            assert client.pause_generation_async.await_count == (1 if cancel_queued else 2)

    asyncio.run(asyncio.wait_for(check(), 2))


def test_wake_commits_before_reporting_metrics():
    from unittest.mock import Mock

    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = AsyncMock()
        client.wake_up_async = AsyncMock(return_value=True)
        engine.logger_manager = SimpleNamespace(
            record_sleep_state=Mock(side_effect=RuntimeError("metrics failed")))
        await _pause_bursts(AsyncLLM.pause_generation)(engine, mode="wait", clear_cache=False)
        with pytest.raises(RuntimeError, match="metrics failed"):
            await _resume_bursts(AsyncLLM.wake_up, wake_up=True)(engine)
        client.wake_up_async.assert_awaited_once_with(None)
        assert client._dsv4_pause_mode is None
        await engine.add(*make_request(0, 32))
        client.add_request_async.assert_awaited_once()

    asyncio.run(check())


def test_non_target_control_uses_native_methods():
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts

    async def check():
        engine = make_frontend()
        engine.engine_core.client_count = 2
        pause, resume, wake = AsyncMock(), AsyncMock(), AsyncMock(return_value=False)
        await _pause_bursts(pause)(engine, mode="wait", clear_cache=False)
        await _resume_bursts(resume)(engine)
        assert not await _resume_bursts(wake, wake_up=True)(engine, tags=["weights"])
        pause.assert_awaited_once_with(engine, mode="wait", clear_cache=False)
        resume.assert_awaited_once_with(engine)
        wake.assert_awaited_once_with(engine, ["weights"])
        assert not hasattr(engine.engine_core, "_dsv4_control")

    asyncio.run(check())


def real_scheduler(threshold=512, *, chunked=True, bench=False):
    """Exercise vLLM's scheduling loops, async updates and CPU block manager."""
    from unittest.mock import MagicMock

    import torch
    from vllm.config import SchedulerConfig
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, ManagerConfig,
    )

    length = 65536 if chunked else 8192
    cfg = MagicMock(kv_transfer_config=None, ec_transfer_config=None,
                    kv_events_config=None, ec_events_config=None,
                    lora_config=None, num_speculative_tokens=5, num_scheduled_spec_tokens=5, num_lookahead_tokens=5,
                    num_hash_lookahead_tokens=0, num_prefill_lookahead_tokens=0,
                    max_in_flight_tokens=8192, use_v2_model_runner=True)
    cfg.scheduler_config = SchedulerConfig(
        max_model_len=length, is_encoder_decoder=False, max_num_seqs=64,
        max_num_batched_tokens=8192, enable_chunked_prefill=chunked,
        long_prefill_token_threshold=threshold, long_prefill_token_threshold_adaptive=True)
    cfg.parallel_config = SimpleNamespace(decode_context_parallel_size=1,
        prefill_context_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=8,
        data_parallel_rank=0, data_parallel_index=0)
    cfg.model_config = SimpleNamespace(max_model_len=length, uses_mrope=False,
        is_encoder_decoder=False, supports_multimodal_inputs=False,
        runner_type="generate", is_diffusion=False, return_sampling_mask=False)
    cfg.is_mm_encoder_only = False
    cfg.observability_config.kv_cache_metrics = False
    cfg.cache_config.num_gpu_blocks = 32768
    cfg.cache_config.enable_prefix_caching = False
    cfg.cache_config.enable_mamba_shared_prefix_checkpoint = False
    cfg.ec_manager_config.get_encoder_cache_manager_obj.return_value = None
    cfg.aux_output_config.enabled = False
    cfg.speculative_config.num_speculative_tokens_per_batch_size = None
    cfg.speculative_config.max_num_new_slots_for_drafting = 0
    cfg.speculative_config.use_eagle.return_value = False
    cfg.speculative_config.use_eagle_block_drop.return_value = False
    cfg.speculative_config.needs_eagle_block_drop.return_value = False
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    manager = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    group = KVCacheGroup.from_layers({"layer": KVCacheLayerConfig(manager, spec)})
    kv = KVCacheConfig(cfg.cache_config.num_gpu_blocks, [], [group])
    scheduler = DSV4DecodeScheduler(cfg, kv, None, block_size=16, hash_block_size=16)
    if bench:
        from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
            DecodeBenchConnector, DecodeBenchConnectorScheduler)
        cfg.kv_transfer_config = MagicMock()
        cfg.kv_transfer_config.get_from_extra_config.return_value = False
        scheduler.connector = object.__new__(DecodeBenchConnector)
        scheduler.connector._kv_cache_config = kv
        scheduler.connector.connector_scheduler = DecodeBenchConnectorScheduler(cfg, kv)
    return scheduler


def enqueue_prompts(scheduler, *lengths, depth=None):
    from vllm.v1.request import Request
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL

    for i, length in enumerate(lengths):
        req = make_request(i, length)[0]
        if depth:
            req.sampling_params.extra_args = {_IDLE_PREFILL: depth}
        scheduler.add_request(Request.from_engine_core_request(req, block_hasher=None))


def test_real_scheduler_decode_behind_two_prefills():
    scheduler = real_scheduler()
    enqueue_prompts(scheduler, 51200, 51200, 32)
    assert scheduler.schedule().num_scheduled_tokens == {"int0": 2730, "int1": 2730, "int2": 32}
    for _ in range(94):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens["int2"] == 6
        assert 0 < output.num_scheduled_tokens["int0"] <= 512
        assert 0 < output.num_scheduled_tokens["int1"] <= 512
        assert output.total_num_scheduled_tokens <= 1024
    assert scheduler.scheduler_config.long_prefill_token_threshold == 512


def test_real_scheduler_no_chunking():
    scheduler = real_scheduler(chunked=False)
    enqueue_prompts(scheduler, 4096)
    assert scheduler.schedule().num_scheduled_tokens == {"int0": 4096}


@pytest.mark.parametrize("threshold", [1, 2, 3, 4, 5, 6, 512])
@pytest.mark.parametrize("count", [1, 2])
def test_real_scheduler_bench_padding(threshold, count):
    scheduler = real_scheduler(threshold, bench=True)
    enqueue_prompts(scheduler, *([4096] * count))
    assert scheduler.schedule().num_scheduled_tokens == {f"int{i}": 6 for i in range(count)}


def test_real_scheduler_idle_hint_expires(monkeypatch):
    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    original, peer = real_scheduler(), real_scheduler()
    enqueue_prompts(original, 51200, depth=1)
    assert original.schedule().total_num_scheduled_tokens == 8192
    enqueue_prompts(peer, 32)
    assert peer.schedule().total_num_scheduled_tokens == 32
    assert original.schedule().total_num_scheduled_tokens <= 1024
    for _ in range(5):
        assert peer.schedule().total_num_scheduled_tokens == 6
        assert 0 < original.schedule().total_num_scheduled_tokens <= 1024


@pytest.mark.parametrize("sleep", [False, True])
def test_cancel_queued_abort_preserves_request(sleep):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts, _sleep_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        started, release = asyncio.Event(), asyncio.Event()

        async def blocked():
            started.set()
            await release.wait()

        client.resume_scheduler_async = blocked
        client.pause_generation_async = client.sleep_async = AsyncMock()
        owner = asyncio.create_task(_resume_bursts(AsyncLLM.resume_generation)(engine))
        await started.wait()
        args = make_request(0, 51200)
        pending = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        assert "int0" in engine._dsv4_pending
        command = (_sleep_bursts(AsyncLLM.sleep)(engine, 0, "abort") if sleep else
                   _pause_bursts(AsyncLLM.pause_generation)(engine, mode="abort", clear_cache=False))
        queued = asyncio.create_task(command)
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        release.set()
        await owner
        client.pause_generation_async.assert_not_awaited()
        assert not args[-1].ready.is_set()
        engine._dsv4_idle_burst._release()
        await pending
        client.add_request_async.assert_awaited_once()

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("applied", [True, False])
def test_failed_cache_cleanup_observes_core_admission(applied):
    from hcu_vllm_das.dsv4_decode import _pause_bursts
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        engine.renderer = SimpleNamespace(clear_mm_cache_async=AsyncMock())
        pause = _pause_bursts(AsyncLLM.pause_generation)
        client.pause_generation_async = AsyncMock()
        await pause(engine, mode="wait", clear_cache=False)
        client.pause_generation_async.side_effect = RuntimeError("cache cleanup failed")
        client.call_utility_all_async = AsyncMock(
            return_value=["keep" if applied else "reject"] * 8)
        with pytest.raises(RuntimeError, match="cache cleanup failed"):
            await pause(engine, mode="keep", clear_cache=True)
        if applied:
            await engine.add(*make_request(0, 32))
            client.add_request_async.assert_awaited_once()
        else:
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(0, 32))

    asyncio.run(asyncio.wait_for(check(), 2))


def test_idle_aggregation_can_be_disabled():
    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config["dsv4_idle_burst_ms"] = 0
        await asyncio.wait_for(engine.add(*make_request(0, 51200)), 0.15)
        engine.engine_core.add_request_async.assert_awaited_once()
        assert not getattr(engine, "_dsv4_idle_burst", None)

    asyncio.run(check())


def test_new_add_expires_only_overlapping_wave(monkeypatch):
    from hcu_vllm_das.dsv4_decode import _expire_idle, _send_with_idle_depth
    from vllm.v1.request import Request

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_idle_burst_ms=1)
        client = engine.engine_core
        ranks = [real_scheduler() for _ in range(2)]
        notices = []

        async def notify(name, epoch):
            assert name == "dsv4_expire_idle"
            notices.append(epoch)
            for scheduler in ranks:
                _expire_idle(SimpleNamespace(scheduler=scheduler), epoch)

        async def send(client, request):
            rank = int(request.request_id[-1]) % 2
            client.reqs_in_flight[request.request_id] = rank
            ranks[rank].add_request(Request.from_engine_core_request(request, block_hasher=None))

        client.call_utility_all_async = notify
        client.add_request_async = _send_with_idle_depth(send).__get__(client)
        await engine.add(*make_request(0, 51200))
        for _ in range(2):
            assert ranks[0].schedule().total_num_scheduled_tokens == 8192
        assert not notices
        await engine.add(*make_request(1, 32))
        await asyncio.sleep(0)
        assert notices == [1]
        assert ranks[1].schedule().total_num_scheduled_tokens == 32
        assert ranks[1].schedule().total_num_scheduled_tokens == 6
        assert ranks[0].schedule().total_num_scheduled_tokens == 1024
        await engine.add(*make_request(3, 32))
        await asyncio.sleep(0)
        assert notices == [1]

        # A late notification for the previous wave cannot affect a new one.
        client.reqs_in_flight.clear()
        ranks[0] = real_scheduler()
        await engine.add(*make_request(4, 51200))
        _expire_idle(SimpleNamespace(scheduler=ranks[0]), 1)
        assert [ranks[0].schedule().total_num_scheduled_tokens for _ in range(7)] == (
            [8192] * 6 + [2048])

    asyncio.run(check())


@pytest.mark.parametrize("value", [-1, 601, True, 1.5, "0"])
def test_invalid_idle_burst_ms(value):
    from hcu_vllm_das.dsv4_decode import use_auto

    cfg = make_frontend().vllm_config
    cfg.additional_config["dsv4_idle_burst_ms"] = value
    with pytest.raises(ValueError, match="dsv4_idle_burst_ms"):
        use_auto(cfg)


def test_v036_dp_control_contracts():
    from inspect import signature

    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import DPLBAsyncMPClient as Client

    signature(AsyncLLM.add_request).bind(None, "req", None, None)
    signature(AsyncLLM._add_request).bind(None, None, None, None, 0, None)
    signature(AsyncLLM.pause_generation).bind(None, mode="abort", clear_cache=False)
    signature(AsyncLLM.sleep).bind(None, 0, "keep")
    signature(AsyncLLM.wake_up).bind(None, tags=["kv_cache"])
    signature(AsyncLLM.resume_generation).bind(None)
    signature(Client.add_request_async).bind(None, None)
    signature(Client.abort_requests_async).bind(None, ["request"])
    signature(Client.get_core_engine_for_request).bind(None, None)
    signature(Client.call_utility_all_async).bind(None, "dsv4_expire_idle", 1)
    signature(Client.pause_generation_async).bind(None, mode="wait", clear_cache=True)


@pytest.mark.parametrize("mode", ["wait", "keep"])
def test_dp_pause_failure_after_policy_change(mode):
    from unittest.mock import Mock

    from hcu_vllm_das.dsv4_decode import _core_admission, _pause_bursts
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import DPEngineCoreProc

    async def check():
        # Run the actual deferred DP pause callback without a device group.
        from vllm.v1.engine.core import CheckpointState
        core = object.__new__(DPEngineCoreProc)
        core._checkpoint_state = CheckpointState.RUNNING
        core.vllm_config = SimpleNamespace(aux_output_config=SimpleNamespace(enabled=False))
        core.scheduler = Mock()
        core.scheduler.set_pause_state.side_effect = lambda s: setattr(core.scheduler, "pause_state", s)
        core.model_executor = Mock()
        core._idle_state_callbacks = []
        core._pause_complete = lambda: False
        core._reset_caches = Mock(side_effect=RuntimeError("reset failed"))
        core.reject_new_requests = False

        async def rpc(**kwargs):
            future = core.pause_generation(**kwargs)
            core._idle_state_callbacks.pop()(core)
            future.result()

        async def policies(name):
            assert name == "dsv4_admission_policy"
            return [_core_admission(core)] * 8

        engine = make_frontend()
        engine.renderer = SimpleNamespace(clear_mm_cache_async=AsyncMock())
        client = engine.engine_core
        client.pause_generation_async = rpc
        client.call_utility_all_async = policies
        pause = _pause_bursts(AsyncLLM.pause_generation)
        previous = "keep" if mode == "wait" else "wait"
        await pause(engine, mode=previous, clear_cache=False)
        with pytest.raises(RuntimeError, match="reset failed"):
            await pause(engine, mode=mode)
        assert client._dsv4_pause_mode == mode
        assert core.reject_new_requests == (mode == "wait")

    asyncio.run(check())


@pytest.mark.parametrize("sleep", [True, False])
def test_abort_settlement_and_rpc_survive_caller_cancel(monkeypatch, sleep):
    from hcu_vllm_das import dsv4_decode as port
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = client.sleep_async = AsyncMock()
        args = make_request(0, 51200)
        pending = asyncio.create_task(engine.add(*args))
        await asyncio.sleep(0)
        settled, release = asyncio.Event(), asyncio.Event()
        settle = port._settle_pending

        async def blocked(engine, mode):
            await settle(engine, mode)
            settled.set()
            await release.wait()

        monkeypatch.setattr(port, "_settle_pending", blocked)
        op = (port._sleep_bursts(AsyncLLM.sleep)(engine, 0, "abort") if sleep else
              port._pause_bursts(AsyncLLM.pause_generation)(engine, clear_cache=False))
        caller = asyncio.create_task(op)
        await settled.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        release.set()
        async with client._dsv4_control.lock:
            client.pause_generation_async.assert_awaited_once()
            assert client._dsv4_pause_mode == (None if sleep else "abort")
        await pending
        assert (await args[-1].get()).finished
        client.add_request_async.assert_not_awaited()

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("lengths, arrivals, expected", [
    ([32, 51200], [0, 10], 12),
    ([51200, 32], [0, 10], 12),
    ([4096, 51200], [0, 10], 12),
    ([51200, 51200, 32], [0, 5, 10], 60),
    ([51200, 32], [0, 290], 290),
    ([51200, 51200, 32, 32], [0, 5, 30, 55], 60),
    ([51200, 51200, 32], [0, 5, 290], 290),
    ([51200, 51200], [0, 10], 310),
    ([51200] * 9, [0] * 9, 300),
    ([51200] * 16, [0] * 9 + [290] * 7, 590),
])
def test_idle_quiet_window_requires_compatible_prompts(monkeypatch, lengths, arrivals, expected):
    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_decode_grace_ms=0)
        now, timers, tasks = [0.0], [], []
        loop = asyncio.get_running_loop()

        def arm(when, callback, *args, **kwargs):
            handle = asyncio.TimerHandle(when, callback, args, loop)
            timers.append((when, callback, handle))
            return handle

        def next_timer():
            return min((t for t in timers if not t[2].cancelled()), key=lambda t: t[0])

        def fire():
            entry = next_timer()
            timers.remove(entry)
            when, callback, _ = entry
            now[0] = max(now[0], when)
            callback()

        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now[0])
            clock.setattr(loop, "call_at", arm)
            for i, (length, arrival) in enumerate(zip(lengths, arrivals)):
                while any(not t[2].cancelled() and t[0] <= arrival / 1000 for t in timers):
                    fire()
                now[0] = arrival / 1000
                tasks.append(asyncio.create_task(engine.add(*make_request(i, length))))
                await asyncio.sleep(0)
            batch = engine._dsv4_idle_burst
            while not batch.ready.is_set():
                fire()
            assert now[0] == pytest.approx(expected / 1000)
            assert not any(not t[2].cancelled() for t in timers)
        await asyncio.gather(*tasks)
        sent = engine.engine_core.add_request_async.await_args_list
        assert len(sent) == len(lengths)
        depth = {2: 1, 16: 2}.get(len(lengths), 0) if min(lengths) == 51200 else 0
        assert all(call.kwargs["_idle_depth"] == depth for call in sent)

    asyncio.run(check())


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_idle_expiry_retries_original_epoch(monkeypatch, failures):
    from hcu_vllm_das.dsv4_decode import _IDLE_EPOCH, _end_idle_wave, _expire_idle

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    async def check():
        client = make_frontend().engine_core
        client.reqs_in_flight["int0"] = 0
        client._dsv4_idle_epoch = 1
        ranks = [real_scheduler() for _ in range(8)]
        for scheduler in ranks:
            enqueue_prompts(scheduler, 51200, depth=1)
            scheduler.requests["int0"].sampling_params.extra_args[_IDLE_EPOCH] = 1
            assert scheduler.schedule().total_num_scheduled_tokens == 8192
        attempts = []

        async def notify(name, epoch):
            assert name == "dsv4_expire_idle"
            attempts.append(epoch)
            for rank, scheduler in enumerate(ranks):
                if rank or len(attempts) > failures:
                    _expire_idle(SimpleNamespace(scheduler=scheduler), epoch)
            if len(attempts) <= failures:
                raise RuntimeError("rank 0 failed")

        client.call_utility_all_async = notify
        _end_idle_wave(client, 1)
        assert client._dsv4_idle_epoch is None
        client._dsv4_idle_epoch = 2
        await asyncio.gather(*client._dsv4_notifications)
        assert attempts == [1] * min(3, failures + 1)
        assert client._dsv4_idle_epoch == 2
        assert not client._dsv4_notifications
        budgets = [s.schedule().total_num_scheduled_tokens for s in ranks]
        if failures < 3:
            assert budgets == [1024] * 8
        # Even the unreachable rank must stop using the original large budget.
        from hcu_vllm_das import dsv4_scheduler as sched
        later = sched.monotonic() + 10
        monkeypatch.setattr(sched, "monotonic", lambda: later)
        assert [s.schedule().total_num_scheduled_tokens for s in ranks] == [1024] * 8

    asyncio.run(check())


@pytest.mark.parametrize("disabled", ["auto", "adaptive", "chunked", "threshold", "connector"])
def test_no_long_quiet_period_without_acceleration(monkeypatch, disabled):
    from hcu_vllm_das.dsv4_decode import _IdleBurst

    engine = make_frontend()
    cfg = engine.vllm_config
    if disabled != "auto":
        cfg.additional_config["dsv4_all2all_backend"] = "deepep_auto"
    cfg.scheduler_config.enable_chunked_prefill = disabled != "chunked"
    cfg.scheduler_config.long_prefill_token_threshold_adaptive = disabled != "adaptive"
    if disabled == "threshold":
        cfg.scheduler_config.long_prefill_token_threshold = 0
    if disabled == "connector":
        cfg.kv_transfer_config = SimpleNamespace(kv_connector="DecodeBenchConnector")
    timers = []
    loop = SimpleNamespace(time=lambda: 0., call_later=lambda *args: timers.append(args),
                           call_at=lambda *args: timers.append(args))
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    burst = engine._dsv4_idle_burst = _IdleBurst(engine)
    burst.count = 1
    burst.shortest = burst.longest = 51200
    delay, check = timers.pop()
    assert delay == 0.012
    check()
    assert burst.ready.is_set() and not timers and not burst.rank_depth


@pytest.mark.parametrize("path", ["pinned", "priority", "disabled", "fanout", "update"])
@pytest.mark.parametrize("operation", ["pause", "sleep"])
def test_control_orders_immediate_send(path, operation):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _sleep_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        started, release = asyncio.Event(), asyncio.Event()
        order = []

        async def send(req):
            client.reqs_in_flight[req.request_id] = 0
            started.set()
            await release.wait()
            order.append("add")

        async def control(*args, **kwargs):
            order.append("control")

        bind_dispatch(client).side_effect = send
        client.pause_generation_async = client.sleep_async = control
        args = make_request(0, 32, rank=0 if path == "pinned" else None)
        if path == "priority":
            args[0].priority = 1
        elif path == "disabled":
            engine.vllm_config.additional_config["dsv4_idle_burst_ms"] = 0
        elif path == "update":
            client.reqs_in_flight[args[0].request_id] = 0
            args[0].resumable = True
        task = asyncio.create_task(client.add_request_async(args[0]) if path == "fanout"
                                   else engine.add(*args))
        await started.wait()
        rpc = (_pause_bursts(AsyncLLM.pause_generation)(engine, mode="wait", clear_cache=False)
               if operation == "pause" else _sleep_bursts(AsyncLLM.sleep)(engine, level=0))
        barrier = asyncio.create_task(rpc)
        while getattr(client, "_dsv4_control", None) is None:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(task, barrier)
        assert order == ["add", "control"]

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("wake", [False, True])
@pytest.mark.parametrize("policy,expected", [("running", None), ("split", "abort"), ("reject", "wait")])
def test_recovery_failure_checks_all_ranks(wake, policy, expected):
    from hcu_vllm_das.dsv4_decode import _pause_bursts, _resume_bursts
    from vllm.v1.engine.async_llm import AsyncLLM

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = AsyncMock()
        await _pause_bursts(AsyncLLM.pause_generation)(engine, mode="wait", clear_cache=False)
        policies = ["running"] * 7 + ["reject"] if policy == "split" else [policy] * 8
        client.call_utility_all_async = AsyncMock(return_value=policies)
        client.wake_up_async = client.resume_scheduler_async = AsyncMock(
            side_effect=RuntimeError("lost reply"))
        method = AsyncLLM.wake_up if wake else AsyncLLM.resume_generation
        with pytest.raises(RuntimeError, match="lost reply"):
            await _resume_bursts(method, wake_up=wake)(engine)
        assert client._dsv4_pause_mode == expected
        client.call_utility_all_async.assert_awaited_once_with("dsv4_admission_policy")

    asyncio.run(check())


def test_rejected_request_never_arms_idle_timer():
    from vllm.exceptions import QueueOverflowError

    async def check():
        engine = make_frontend()
        engine.scheduler_config.max_num_queued_reqs = 0
        with pytest.raises(QueueOverflowError):
            await engine.add(*make_request(0, 51200))
        assert getattr(engine, "_dsv4_idle_burst", None) is None

    asyncio.run(check())


def test_real_scheduler_wide_prefills_leave_full_verification_groups():
    scheduler = real_scheduler(threshold=1023)
    enqueue_prompts(scheduler, *([51200] * 8 + [1] * 8))
    assert len(scheduler.schedule().num_scheduled_tokens) == 16
    for _ in range(3):
        output = scheduler.schedule()
        assert [output.num_scheduled_tokens.get(f"int{i}") for i in range(8, 16)] == [6] * 8
        assert output.total_num_scheduled_tokens <= 8192
        assert scheduler.scheduler_config.long_prefill_token_threshold == 1023


@pytest.mark.parametrize("departure", ["abort", "cancel", "send_error"])
def test_released_wave_losing_member_revokes_depth(departure):
    from hcu_vllm_das.dsv4_decode import _IDLE_EPOCH

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config["dsv4_all2all_backend"] = "deepep_auto"
        client = engine.engine_core
        client.call_utility_all_async = AsyncMock()
        sent = []

        async def send(req):
            client.reqs_in_flight[req.request_id] = 0
            client.engine_inflight[0] += 1
            if departure == "send_error" and sent:
                raise RuntimeError("ADD failed")
            sent.append((req.sampling_params.extra_args or {}).get(_IDLE_EPOCH))

        bind_dispatch(client).side_effect = send
        tasks = [asyncio.create_task(engine.add(*make_request(i))) for i in range(2)]
        await asyncio.sleep(0)
        burst = engine._dsv4_idle_burst
        burst._release()
        assert burst.epoch == 1
        if departure == "abort":
            engine.output_processor.abort_requests(["int0"], internal=True)
        elif departure == "cancel":
            tasks[0].cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        if departure == "send_error":
            assert any(isinstance(result, RuntimeError) for result in results)
        elif departure == "cancel":
            assert tasks[0].cancelled()
        else:
            assert results == [None, None]
        await asyncio.sleep(0)
        assert len(sent) == 1 and client._dsv4_idle_epoch is None
        if sent[0]:
            client.call_utility_all_async.assert_awaited_once_with("dsv4_expire_idle", 1)
        assert not engine._dsv4_pending

    asyncio.run(check())


def test_abort_sent_wave_expires_once_and_ignores_stale_failure():
    from hcu_vllm_das.dsv4_decode import _abort_idle_wave, _end_idle_wave

    async def check():
        client = make_frontend().engine_core
        client._dsv4_idle_epoch = 2
        client.reqs_in_flight.update({"int1": 0, "int2": 1})
        client.call_utility_all_async = AsyncMock()
        abort = AsyncMock()
        dispatch = _abort_idle_wave(abort)
        _end_idle_wave(client, 1)
        await dispatch(client, ["unrouted"])
        assert client._dsv4_idle_epoch == 2
        await dispatch(client, ["int1"])
        await dispatch(client, ["int2"])
        await asyncio.sleep(0)
        assert client._dsv4_idle_epoch is None
        client.call_utility_all_async.assert_awaited_once_with("dsv4_expire_idle", 2)
        assert abort.await_count == 3

    asyncio.run(check())


def test_wide_adaptive_floor_respects_smaller_step_budget():
    scheduler = real_scheduler()
    enqueue_prompts(scheduler, 51200, 51200, 51200, 32)
    assert scheduler.schedule().num_scheduled_tokens["int3"] == 32
    scheduler.max_num_scheduled_tokens = 3072
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["int3"] == 6
    assert output.total_num_scheduled_tokens == 3072
    assert scheduler.adaptive_long_prefill_threshold
    assert scheduler.scheduler_config.long_prefill_token_threshold == 512


@pytest.mark.parametrize("sleep", [True, False])
@pytest.mark.parametrize("mode", ["wait", "abort"])
@pytest.mark.parametrize("outcome", ["ok", "error", "cancel"])
def test_parent_submission_precedes_control(sleep, mode, outcome):
    from unittest.mock import Mock
    from vllm.v1.engine.async_llm import AsyncLLM
    from hcu_vllm_das import dsv4_decode as port

    async def check():
        engine = make_frontend()
        engine.errored = False
        engine.vllm_config.cache_config.kv_sharing_fast_prefill = False
        engine.input_processor = Mock()
        engine._run_output_handler = Mock()
        client = engine.engine_core
        events = []
        entered, release = asyncio.Event(), asyncio.Event()
        rolling_back, finish = asyncio.Event(), asyncio.Event()
        request = make_request(3, 64)[0]
        request.sampling_params.n = 3

        async def send(req):
            i = len(events)
            client.reqs_in_flight[req.request_id] = i
            client.engine_inflight[i] += 1
            events.append("add")
            if i == 0:
                entered.set()
                await release.wait()
            elif i == 1 and outcome == "error":
                raise RuntimeError("failed child")
            await asyncio.sleep(0)

        async def rollback(ids):
            if len(ids) > 1:
                rolling_back.set()
                await finish.wait()
                events.append("rollback")

        async def control(*args, **kwargs):
            events.append("control")

        bind_dispatch(client).side_effect = send
        client.abort_requests_async = rollback
        client.sleep_async = client.pause_generation_async = control
        add = port._track_fanout(AsyncLLM.add_request)
        parent = asyncio.create_task(add(engine, request.request_id, request, request.params))
        ready = asyncio.create_task(entered.wait())
        await asyncio.wait((parent, ready), return_when=asyncio.FIRST_COMPLETED)
        if parent.done():
            ready.cancel()
            await parent
            pytest.fail("parent returned before first child dispatch")
        rpc = (port._sleep_bursts(AsyncLLM.sleep)(engine, level=0, mode=mode)
               if sleep else port._pause_bursts(AsyncLLM.pause_generation)(
                   engine, mode=mode, clear_cache=False))
        barrier = asyncio.create_task(rpc)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if outcome == "cancel":
            parent.cancel()
        release.set()
        if outcome != "ok":
            await rolling_back.wait()
            await asyncio.sleep(0)
            finish.set()
        result, _ = await asyncio.gather(parent, barrier, return_exceptions=True)
        await barrier
        if outcome == "ok":
            assert events == ["add"] * 3 + ["control"]
            assert not isinstance(result, BaseException)
        else:
            assert events[-2:] == ["rollback", "control"]
            expected = RuntimeError if outcome == "error" else asyncio.CancelledError
            assert isinstance(result, expected)
            assert not engine.output_processor.request_states
        assert not client._dsv4_direct_sends
        assert not getattr(client, "_dsv4_fanouts", {})

    asyncio.run(asyncio.wait_for(check(), 3))


@pytest.mark.parametrize("depth", [2, 4, 8])
def test_short_prompt_interrupts_busy_wave(monkeypatch, depth):
    from vllm.v1.request import Request
    from hcu_vllm_das.dsv4_decode import _IDLE_EPOCH

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    scheduler = real_scheduler()
    enqueue_prompts(scheduler, *([51200] * depth), depth=depth)
    for req in scheduler.waiting:
        req.sampling_params.extra_args[_IDLE_EPOCH] = 1
    assert scheduler.schedule().total_num_scheduled_tokens == 8192
    short = make_request(99, 32)[0]
    scheduler.add_request(Request.from_engine_core_request(short, block_hasher=None))
    for step in range(2, 102):
        output = scheduler.schedule()
        if "int99" in output.num_scheduled_tokens:
            break
    assert step == 2
    assert output.num_scheduled_tokens["int99"] == 32
    if depth == 2:
        assert output.num_scheduled_tokens == {"int0": 496, "int1": 496, "int99": 32}
    assert len(output.num_scheduled_tokens) == depth + 1
    assert output.total_num_scheduled_tokens <= 1024
    for _ in range(10):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens["int99"] == 6
        assert len(output.num_scheduled_tokens) == depth + 1
        assert output.total_num_scheduled_tokens <= 1024


async def _route_idle_batch(lengths, budget=8192, *, pressure=None):
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.request import Request
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
    from hcu_vllm_das.dsv4_decode import _single_client_route

    engine = make_frontend()
    engine.vllm_config.additional_config.update(
        dsv4_all2all_backend="deepep_auto", dsv4_idle_burst_ms=1)
    engine.scheduler_config.max_num_scheduled_tokens = budget
    client = engine.engine_core
    client.streaming_reqs = set()
    client.eng_start_index = 0
    client.call_utility_all_async = AsyncMock()
    if pressure == "initial":
        client.lb_engines[-1] = [8, 0, 0.9]
    route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)
    batches = [[] for _ in range(8)]
    encoder, decoder = MsgpackEncoder(), MsgpackDecoder(EngineCoreRequest)

    async def send(req):
        rank = route(client, req)
        decoded = decoder.decode(encoder.encode(req))
        batches[rank].append(Request.from_engine_core_request(decoded, block_hasher=None))
        if pressure == "mid_wave":
            client.lb_engines[-1] = [8, 0, 0.9]

    bind_dispatch(client).side_effect = send
    await asyncio.gather(*(engine.add(*make_request(i, n)) for i, n in enumerate(lengths)))
    return batches


@pytest.mark.parametrize("shortest,longest", [
    (512, 512), (1023, 1023), (1024, 1024), (1025, 1025),
    (4095, 4095), (4096, 4096), (4097, 4097), (4095, 4097), (1024, 1025)])
def test_idle_boundary_lengths(monkeypatch, shortest, longest):
    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    batches = asyncio.run(_route_idle_batch([shortest] * 32 + [longest] * 32))
    ranks = [real_scheduler() for _ in batches]
    for scheduler, batch in zip(ranks, batches):
        assert len(batch) == 8
        for req in batch:
            scheduler.add_request(req)
    for step in range(1, 42):
        decoding = any(len(s.running) > len(s._inflight_prefills) for s in ranks)
        tokens = [s.schedule().total_num_scheduled_tokens for s in ranks]
        if decoding:
            assert max(tokens) <= 1024
        if all(len(s.running) == 8 and not s._inflight_prefills for s in ranks):
            break
    assert step == (longest + 1023) // 1024


@pytest.mark.parametrize("count", [8, 16, 25, 32])
@pytest.mark.parametrize("delay", [1, 3])
def test_whole_rank_misses_first_dp_step(monkeypatch, count, delay):
    from vllm.v1.engine.core import DPEngineCoreProc
    from hcu_vllm_das import dsv4_decode as port

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    batches = asyncio.run(_route_idle_batch([51200] * count))
    cores = [SimpleNamespace(scheduler=real_scheduler(), prefill_schedule_interval=1)
             for _ in batches]
    throttle = port._track_dp_step(DPEngineCoreProc._should_throttle_prefills)
    share = 8192 // max(map(len, batches))
    shared_poll = max(map(len, batches)) > 2
    peer_decode = (51200 + share - 1) // share + int(shared_poll)
    for tick in range(peer_decode + delay + 1):
        for rank, core in enumerate(cores):
            # Dummy passes skip schedule() but still advance the DP clock.
            arrival = delay if rank == 7 else 0
            if tick < arrival:
                continue
            if tick == arrival:
                for req in batches[rank]:
                    core.scheduler.add_request(req)
            core.step_counter = tick
            tokens = core.scheduler.schedule(throttle(core)).total_num_scheduled_tokens
            if tick >= peer_decode:
                if rank == 7:
                    assert 0 < tokens <= 1024
                else:
                    assert tokens == 6 * len(batches[rank])
            elif shared_poll and tick == 0:
                assert tokens == 0
            elif tick == arrival or tick == 1:
                assert tokens > 1024


@pytest.mark.parametrize("length", [512, 1024, 4096])
def test_wide_wave_collects_partial_adds_on_shared_tick(monkeypatch, length):
    from vllm.v1.engine.core import DPEngineCoreProc
    from hcu_vllm_das.dsv4_decode import _track_dp_step

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    batches = asyncio.run(_route_idle_batch([length] * 64))
    throttle = _track_dp_step(DPEngineCoreProc._should_throttle_prefills)
    for i, batch in enumerate(batches):
        scheduler = real_scheduler()
        core = SimpleNamespace(scheduler=scheduler, prefill_schedule_interval=1, step_counter=0)
        for req in batch[:i + 1]:
            scheduler.add_request(req)
        assert scheduler.schedule(throttle(core)).total_num_scheduled_tokens == 0
        for req in batch[i + 1:]:
            scheduler.add_request(req)
        for step in range(1, (length + 1023) // 1024 + 1):
            core.step_counter = step
            assert scheduler.schedule(throttle(core)).total_num_scheduled_tokens == min(
                8192, 8 * length)
        assert not scheduler._inflight_prefills
        core.step_counter += 1
        assert scheduler.schedule(throttle(core)).total_num_scheduled_tokens == 48


@pytest.mark.parametrize("pressure", ["initial", "mid_wave"])
def test_high_kv_mixed_idle_wave(monkeypatch, pressure):
    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    batches = asyncio.run(_route_idle_batch([32] + [51200] * 15, pressure=pressure))
    assert max(map(len, batches)) == 3 and not batches[7]
    ranks = [real_scheduler() for _ in batches]
    for scheduler, batch in zip(ranks, batches):
        for req in batch:
            scheduler.add_request(req)
    for step in range(20):
        outputs = [s.schedule() for s in ranks]
        assert outputs[0].num_scheduled_tokens["int0"] == (6 if step else 32)
        if step:
            assert max(o.total_num_scheduled_tokens for o in outputs) <= 1024


@pytest.mark.parametrize("budget", [8192, 7168, 6144])
@pytest.mark.parametrize("count", [25, 32])
def test_idle_actual_step_budget(monkeypatch, count, budget):
    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    batches = asyncio.run(_route_idle_batch([51200] * count, budget))
    share = budget // 4
    for batch in (batches[0], batches[-1]):
        scheduler = real_scheduler()
        scheduler.max_num_scheduled_tokens = budget
        scheduler.scheduler_config.max_num_scheduled_tokens = budget
        for req in batch:
            scheduler.add_request(req)
        first = scheduler.schedule()
        assert list(first.num_scheduled_tokens.values()) == [share] * len(batch)
        for step in range(2, 205):
            output = scheduler.schedule()
            assert output.total_num_scheduled_tokens <= budget
            if not scheduler._inflight_prefills:
                break
        assert step == (51200 + share - 1) // share
        assert scheduler.max_num_scheduled_tokens == budget


@pytest.mark.parametrize("count,short", [
    (9, False), (17, False), (23, False), (25, False), (31, False),
    (33, False), (63, False), (25, True)])
def test_uneven_idle_wave_stops_ht_before_decode(monkeypatch, count, short):
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from vllm.v1.request import Request
    from hcu_vllm_das.dsv4_decode import _single_client_route

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_idle_burst_ms=1)
        client = engine.engine_core
        client.streaming_reqs = set()
        client.eng_start_index = 0
        client.call_utility_all_async = AsyncMock()
        route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)
        ranks = [real_scheduler() for _ in range(8)]

        async def send(req):
            rank = route(client, req)
            ranks[rank].add_request(Request.from_engine_core_request(req, block_hasher=None))

        bind_dispatch(client).side_effect = send
        requests = [make_request(i, 32 if short and i == 0 else 51200) for i in range(count)]
        await asyncio.gather(*(engine.add(*args) for args in requests))
        low = count // 8
        assert list(client.engine_inflight.values()) == [
            low + int(i < count % 8) for i in range(8)]
        for iteration in range(410):
            decoding = [len(s.running) - len(s._inflight_prefills) for s in ranks]
            tokens = [s.schedule().total_num_scheduled_tokens for s in ranks]
            if iteration == 0 and not short:
                assert min(tokens) > 1024
            if any(decoding):
                assert max(tokens) <= 1024, (decoding, tokens)
            if sum(decoding) == count:
                break
        assert sum(decoding) == count
        if not short:
            # Keep the time to last prefill at the native heavier rank's
            # step count. A long tail of small chunks also fails this test.
            share = 8192 // (low + 1)
            assert iteration == (51200 + share - 1) // share

    asyncio.run(check())


def test_priority_scan_avoids_copying_backlog(monkeypatch):
    from vllm.v1.core.sched.request_queue import PriorityRequestQueue

    class Heap(list):
        def __getitem__(self, key):
            assert not isinstance(key, slice), "priority backlog copied"
            return super().__getitem__(key)

    scheduler = real_scheduler()
    enqueue_prompts(scheduler, *([32] * 256))
    queue = PriorityRequestQueue()
    queue._heap = Heap()
    for req in scheduler.waiting:
        queue.add_request(req)
    scheduler.waiting = queue
    monkeypatch.setattr(AsyncScheduler, "schedule", lambda self, throttle: None)
    scheduler.schedule()
    assert len(queue) == 256


@pytest.mark.parametrize("block", ["send", "reply", "sibling_error"])
def test_utility_timeout_reclaims_only_owned_calls(monkeypatch, block):
    from vllm.v1.engine.core_client import DPLBAsyncMPClient, _process_utility_output
    from hcu_vllm_das import dsv4_decode as port

    monkeypatch.setattr(port, "_UTILITY_TIMEOUT", 0.02)

    async def check():
        client = make_frontend().engine_core
        client.client_index = 0
        client.utility_results = {}
        client.resources = SimpleNamespace(output_queue_task=None)
        client._ensure_output_queue_task = port._track_utility_results(
            lambda self: setattr(self.resources, "output_queue_task", True)).__get__(client)
        if block != "send":
            client._ensure_output_queue_task()
        client._call_utility_async = DPLBAsyncMPClient._call_utility_async.__get__(client)
        client.call_utility_all_async = DPLBAsyncMPClient.call_utility_all_async.__get__(client)
        client.encoder = SimpleNamespace(encode=lambda message: message)
        unrelated = asyncio.get_running_loop().create_future()
        client.utility_results[123] = unrelated
        late = []

        def reply(call_id):
            data = SimpleNamespace(call_id=call_id, failure_message=None,
                                   result=SimpleNamespace(result="running"))
            _process_utility_output(data, client.utility_results)

        async def send(message, engine):
            call_id = message[2]
            if engine == 7:
                late.append(call_id)
                if block != "reply":
                    await asyncio.Event().wait()
            elif block == "sibling_error" and engine == 0:
                raise RuntimeError("rank failed")
            else:
                reply(call_id)

        client._send_input_message = send
        expected = RuntimeError if block == "sibling_error" else TimeoutError
        for _ in range(3):
            with pytest.raises(expected):
                await port._utility(client, "dsv4_admission_policy")
        assert len(late) == 3
        assert len(client.utility_results) == 1
        for call_id in late:
            reply(call_id)
        assert client.utility_results == {123: unrelated} and not unrelated.done()
        reply(123)
        assert await unrelated == "running"

    asyncio.run(asyncio.wait_for(check(), 2))


@pytest.mark.parametrize("depth", [2, 4, 8])
def test_late_idle_add_cannot_restore_ht(monkeypatch, depth):
    from vllm.v1.request import Request
    from hcu_vllm_das.dsv4_decode import _IDLE_EPOCH, _IDLE_PREFILL

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    ranks = [real_scheduler() for _ in range(8)]

    def submit(rank, i):
        req = make_request(i, 51200)[0]
        req.sampling_params.extra_args = {_IDLE_PREFILL: depth, _IDLE_EPOCH: 1}
        rank.add_request(Request.from_engine_core_request(req, block_hasher=None))

    for rank in ranks:
        for i in range(depth - int(rank is ranks[-1])):
            submit(rank, i)
    # A dummy step on the lagging rank still advances every other rank.
    first = [rank.schedule().total_num_scheduled_tokens for rank in ranks]
    assert first[:-1] == [8192] * 7
    if depth > 2:
        assert first[-1] == 0
    submit(ranks[-1], depth - 1)
    assert first[-1] <= 1024
    for _ in range((51200 * depth + 8191) // 8192):
        step = [rank.schedule().total_num_scheduled_tokens for rank in ranks]
        assert 0 < step[-1] <= 1024
    assert step[:-1] == [depth * 6] * 7


@pytest.mark.parametrize("pressure", ["initial", "mid_wave"])
def test_high_kv_fallback_drops_idle_depth(monkeypatch, pressure):
    from vllm.v1.request import Request

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    from hcu_vllm_das.dsv4_decode import _IDLE_PREFILL, _single_client_route
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_idle_burst_ms=1)
        client = engine.engine_core
        if pressure == "initial":
            client.lb_engines[-1] = [8, 0, 0.9]
        client.call_utility_all_async = AsyncMock()
        client.streaming_reqs = set()
        client.eng_start_index = 0
        route = _single_client_route(DPLBAsyncMPClient.get_core_engine_for_request)
        depths = []
        ranks = [real_scheduler() for _ in range(8)]

        async def send(req):
            rank = route(client, req)
            ranks[rank].add_request(Request.from_engine_core_request(req, block_hasher=None))
            depths.append((req.sampling_params.extra_args or {}).get(_IDLE_PREFILL))
            if pressure == "mid_wave":
                client.lb_engines[-1] = [8, 0, 0.9] if len(depths) == 1 else [0, 0, 0.0]

        bind_dispatch(client).side_effect = send
        await asyncio.gather(*(engine.add(*make_request(i, 51200)) for i in range(16)))
        assert len(client.reqs_in_flight) == 16
        if pressure == "initial":
            assert not any(depths)
            assert client.engine_inflight[7] == 0
            assert max(client.engine_inflight.values()) >= 3
        else:
            assert depths == [2] + [None] * 15
            client.call_utility_all_async.assert_awaited_once_with("dsv4_expire_idle", 1)
        for _ in range(15):
            assert max(s.schedule().total_num_scheduled_tokens for s in ranks) <= 1024

        # Independent, ongoing traffic keeps its normal scheduling policy.
        client.lb_engines[-1] = [8, 0, 0.9]
        client.add_request_async = AsyncMock()
        sent = bind_dispatch(client)
        await engine.add(*make_request(99, 51200))
        assert not sent.await_args.args[0].sampling_params.extra_args

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["transient", "permanent", "timeout"])
def test_failed_admission_query_recovery(monkeypatch, failure):
    from hcu_vllm_das import dsv4_decode as port
    from vllm.exceptions import RetryableRequestError
    from vllm.v1.engine.async_llm import AsyncLLM

    monkeypatch.setattr(port, "_UTILITY_TIMEOUT", 0.02, raising=False)

    async def check():
        engine = make_frontend()
        client = engine.engine_core
        client.pause_generation_async = AsyncMock()
        pause = port._pause_bursts(AsyncLLM.pause_generation)
        await pause(engine, mode="wait", clear_cache=False)
        client.pause_generation_async.side_effect = RuntimeError("cache cleanup")
        started = asyncio.Event()
        calls = []

        async def query(name):
            calls.append(name)
            started.set()
            if failure == "timeout":
                await asyncio.Event().wait()
            if failure == "permanent" or len(calls) == 1:
                raise RuntimeError("lost reply")
            return ["keep"] * 8

        client.call_utility_all_async = query
        rpc = asyncio.create_task(pause(engine, mode="keep", clear_cache=False))
        await started.wait()
        if failure == "timeout":
            rpc.cancel()
            with pytest.raises(asyncio.CancelledError):
                await rpc
            async with client._dsv4_control.lock:
                pass
        else:
            with pytest.raises(RuntimeError, match="cache cleanup"):
                await rpc
        if failure == "transient":
            assert client._dsv4_pause_mode == "keep"
            assert len(calls) == 2
            await engine.add(*make_request(0, 32))
            client.add_request_async.assert_awaited_once()
            client.add_request_async.reset_mock()
        else:
            assert client._dsv4_pause_mode == "unknown"
            assert len(calls) == 3
            with pytest.raises(RetryableRequestError):
                await engine.add(*make_request(0, 32))
        client.resume_scheduler_async = AsyncMock()
        await port._resume_bursts(AsyncLLM.resume_generation)(engine)
        await engine.add(*make_request(1, 32))
        client.add_request_async.assert_awaited_once()

    asyncio.run(asyncio.wait_for(check(), 1))


def test_stalled_expiry_has_local_fallback(monkeypatch):
    from hcu_vllm_das import dsv4_decode as port, dsv4_scheduler as sched

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    monkeypatch.setattr(port, "_UTILITY_TIMEOUT", 0.02, raising=False)
    now = [0.]
    monkeypatch.setattr(sched, "monotonic", lambda: now[0], raising=False)

    async def check():
        client = make_frontend().engine_core
        client._dsv4_idle_epoch = 1
        client.reqs_in_flight["int0"] = 0

        async def stall(*args):
            await asyncio.Event().wait()

        client.call_utility_all_async = AsyncMock(side_effect=stall)
        scheduler = real_scheduler()
        enqueue_prompts(scheduler, 51200, depth=1)
        scheduler.requests["int0"].sampling_params.extra_args[port._IDLE_EPOCH] = 1
        assert scheduler.schedule().total_num_scheduled_tokens == 8192
        # Constructing a real scheduler can take over a second on a busy
        # worker. Bound the stalled notification retries, excluding setup.
        port._end_idle_wave(client, 1)
        await asyncio.wait_for(asyncio.gather(*client._dsv4_notifications), 1)
        assert client.call_utility_all_async.await_count == 3
        now[0] += 10
        assert scheduler.schedule().total_num_scheduled_tokens == 1024

    asyncio.run(check())


def test_lease_renewal_cannot_revive_expired_wave(monkeypatch):
    from hcu_vllm_das import dsv4_decode as port, dsv4_scheduler as sched

    monkeypatch.setenv("HCU_VLLM_DSV4_EXACT_DP_LOAD", "1")
    now = [0.0]
    monkeypatch.setattr(sched, "monotonic", lambda: now[0])
    scheduler = real_scheduler()
    enqueue_prompts(scheduler, 51200, depth=1)
    scheduler.requests["int0"].sampling_params.extra_args[port._IDLE_EPOCH] = 1
    assert scheduler.schedule().total_num_scheduled_tokens == 8192
    now[0] = 2.0
    scheduler.renew_idle(1)
    now[0] = 4.0
    scheduler.renew_idle(2)
    assert scheduler.schedule().total_num_scheduled_tokens == 8192
    now[0] = 5.0
    scheduler.renew_idle(1)
    assert scheduler.schedule().total_num_scheduled_tokens == 1024


def test_renew_only_while_prefilling(monkeypatch):
    from hcu_vllm_das import dsv4_decode as port

    monkeypatch.setattr(port, "_IDLE_LEASE_SECONDS", 0.03)

    async def check():
        engine = make_frontend()
        engine.vllm_config.additional_config.update(
            dsv4_all2all_backend="deepep_auto", dsv4_idle_burst_ms=1)
        client = engine.engine_core
        renewed = asyncio.Event()
        calls = []

        async def notify(name, epoch):
            calls.append((name, epoch))
            if name == "dsv4_renew_idle":
                renewed.set()

        async def send(req):
            client.reqs_in_flight[req.request_id] = 0

        client.call_utility_all_async = notify
        bind_dispatch(client).side_effect = send
        await engine.add(*make_request(0, 51200))
        await renewed.wait()
        engine.output_processor.request_states["int0"].is_prefilling = False
        await client._dsv4_renewal
        await asyncio.gather(*client._dsv4_notifications)
        assert calls == [("dsv4_renew_idle", 1), ("dsv4_expire_idle", 1)]
        assert client._dsv4_idle_epoch is None

    asyncio.run(asyncio.wait_for(check(), 1))
