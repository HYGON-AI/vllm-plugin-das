# SPDX-License-Identifier: Apache-2.0
"""DP-local budget transitions for V4 Flash without loading weights."""
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from hcu_vllm_das.dsv4_scheduler import DSV4DecodeScheduler


def make_scheduler():
    scheduler = object.__new__(DSV4DecodeScheduler)
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=512)
    scheduler.max_num_scheduled_tokens = 8192
    scheduler.adaptive_long_prefill_threshold = True
    scheduler._inflight_prefills = set()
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
        scheduler._inflight_prefills = set(range(chunks))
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
    from collections import Counter
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    from hcu_vllm_das.dsv4_decode import _single_client_route

    client = object.__new__(DPLBAsyncMPClient)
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


@pytest.mark.parametrize("clients,usage", [(1, 0.8), (2, 0.0), (1, 0.0)])
def test_dp_snapshot_restored(clients, usage):
    from hcu_vllm_das.dsv4_decode import _single_client_route

    snapshot = [[1, 0, usage] for _ in range(8)]
    client = SimpleNamespace(client_count=clients, lb_engines=snapshot,
                             core_engines=list(range(8)), reqs_in_flight={})
    request = SimpleNamespace(request_id="r", data_parallel_rank=None, resumable=False)

    def fail(client, request):
        assert (client.lb_engines is snapshot) == (clients != 1 or usage > 0.5)
        raise RuntimeError("failed route")

    with pytest.raises(RuntimeError, match="failed route"):
        _single_client_route(fail)(client, request)
    assert client.lb_engines is snapshot


def test_idle_short_burst_and_cancellation():
    import asyncio
    from hcu_vllm_das.dsv4_decode import _align_idle_burst

    async def check():
        client = SimpleNamespace(client_count=1, core_engines=list(range(8)),
                                 reqs_in_flight={})
        engine = SimpleNamespace(engine_core=client)
        calls = []

        @_align_idle_burst
        async def add(engine, request, prompt, parent_req, index, queue):
            calls.append(index)

        def send(index, length=4096, rank=None):
            r = SimpleNamespace(resumable=False, data_parallel_rank=rank,
                                prompt_token_ids=range(length))
            return add(engine, r, None, None, index, None)

        pending = [asyncio.create_task(send(i)) for i in range(3)]
        await asyncio.sleep(0)
        assert not calls
        pending[1].cancel()
        await send(3, 16384, 2)
        client.reqs_in_flight["other"] = 0
        await send(4, rank=1)
        assert calls == [3, 4]
        await asyncio.gather(*pending, return_exceptions=True)
        assert calls == [3, 4, 0, 2]
        assert engine._dsv4_idle_burst is None

    asyncio.run(check())


def test_idle_burst_shared_deadline(monkeypatch):
    import asyncio
    from hcu_vllm_das.dsv4_decode import _IdleBurst

    timers = []
    loop = SimpleNamespace(time=lambda: 1.0,
                           call_later=lambda *args: timers.append(args),
                           call_at=lambda *args: timers.append(args))
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: loop)
    for count in (1, 2, 3, 16):
        engine = SimpleNamespace()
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
    import asyncio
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
