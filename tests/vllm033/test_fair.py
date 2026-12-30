from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_vllm_das import dsa_cache_scheduler as scheduler
from test_spf import fixture, submit
from vllm.v1.request import RequestStatus


def queue(limit, arrival=-121):
    engine = fixture()
    engine._spf_max_wait = limit
    for ident, size, started in (("first", 15744, arrival), ("second", 14336, arrival + 1),
                                 ("mid", 4864, -5), ("hot", 640, -3), ("hot2", 1280, -1)):
        submit(engine, ident, size)
        engine._spf_arrivals[ident] = (size, 0, started)
    return engine


@pytest.mark.parametrize("limit,arrival,chosen", [(0, -121, "mid"), (120, -119.99, "mid"),
                                                (120, -120, "first"), (120, -140, "first")])
def test_oldest_only_at_boundary(limit, arrival, chosen):
    engine = queue(limit, arrival)
    clock = SimpleNamespace(monotonic=lambda: 0, time_ns=lambda: 0)
    with patch.object(scheduler, "time", clock):
        result = engine.schedule()
    counts = result.num_scheduled_tokens
    assert list(counts)[:3] == ["hot", "hot2", chosen]
    assert sum(counts.values()) == 8192
    if chosen == "first":
        assert list(counts) == ["hot", "hot2", "first"]
        assert [item.request_id for item in engine.waiting] == ["second", "mid"]


def test_does_not_displace_active_or_compromise_drain():
    engine = fixture()
    engine._spf_max_wait = 60
    active = submit(engine, "active", 15872)
    assert engine.schedule().num_scheduled_tokens == {"active": 8192}
    submit(engine, "old", 15104)
    submit(engine, "short", 761)
    clock = SimpleNamespace(monotonic=lambda: 140, time_ns=lambda: 0)
    with patch.object(scheduler, "time", clock):
        counts = engine.schedule().num_scheduled_tokens
    assert counts == {"active": 7424, "short": 761}
    assert active.num_computed_tokens == 15616
    engine.finish_requests(["short"], RequestStatus.FINISHED_STOPPED)
    assert engine.schedule().num_scheduled_tokens == {"active": 256, "old": 7936}
    engine.finish_requests(["active"], RequestStatus.FINISHED_STOPPED)
    assert engine.schedule().num_scheduled_tokens == {"old": 7168}
    engine.finish_requests(["old"], RequestStatus.FINISHED_STOPPED)
    assert not engine.waiting and not engine.running


def test_disabled_preserves_spill_behavior():
    engine = fixture()
    engine._spf_max_wait = 0
    submit(engine, "active", 15872)
    engine.schedule()
    submit(engine, "old", 15104)
    submit(engine, "short", 761)
    assert engine.schedule().num_scheduled_tokens == {"active": 7424, "short": 761, "old": 7}


def test_spill_veto_restores_queue_on_interruption():
    engine = fixture()
    engine._spf_max_wait = 90
    submit(engine, "active", 15872)
    engine.schedule()
    submit(engine, "short", 761)
    submit(engine, "old", 15104)
    original = tuple(engine.waiting)
    def interrupt(instance, flag):
        assert [item.request_id for item in instance.waiting] == ["short"]
        raise RuntimeError("test")
    with patch.object(scheduler.Scheduler, "schedule", interrupt):
        with pytest.raises(RuntimeError, match="test"):
            engine.schedule()
    assert tuple(engine.waiting) == original
    assert engine.scheduler_config.long_prefill_token_threshold == 0


def test_aged_request_starts_even_at_narrow_boundary():
    engine = fixture()
    engine._spf_max_wait = 90
    submit(engine, "active", 15872)
    engine.schedule()
    submit(engine, "oldest", 15744)
    submit(engine, "fresher", 8448)
    engine._spf_arrivals["fresher"] = (8448, 0, 89)
    clock = SimpleNamespace(monotonic=lambda: 91, time_ns=lambda: 0)
    with patch.object(scheduler, "time", clock):
        counts = engine.schedule().num_scheduled_tokens
    assert counts == {"active": 7680, "oldest": 512}


def test_priority_and_interruption():
    engine = queue(60)
    engine.waiting[0].priority = 1
    with patch.object(scheduler.Scheduler, "schedule", lambda self, flag: list(self.waiting)):
        assert engine.schedule()[0].request_id == "first"
    engine.waiting[0].priority = 0
    original = tuple(engine.waiting)
    with patch.object(scheduler.Scheduler, "schedule", side_effect=RuntimeError("test")):
        with pytest.raises(RuntimeError, match="test"):
            engine.schedule()
    assert tuple(engine.waiting) == original


def test_protection_under_sustained_arrivals():
    def begin(limit):
        engine = fixture()
        engine._spf_max_wait = limit
        submit(engine, "old", 15872)
        for step in range(1, 12):
            arrivals = [f"short-{step}-{index}" for index in range(8)]
            for ident in arrivals:
                submit(engine, ident, 1024)
                engine._spf_arrivals[ident] = (1024, 0, step)
            clock = SimpleNamespace(monotonic=lambda: step, time_ns=lambda: 0)
            with patch.object(scheduler, "time", clock):
                result = engine.schedule().num_scheduled_tokens
            if "old" in result:
                assert result["old"] == 4096 and sum(result.values()) == 8192
                return step
            engine.finish_requests(list(result), RequestStatus.FINISHED_STOPPED)
        return None
    assert begin(0) is None
    assert begin(6) == 6


def test_slot_cap_stops_short_saturation_at_max_num_seqs_one():
    engine = fixture()
    engine.scheduler_config.max_num_seqs = 1
    engine.max_num_running_reqs = 1
    engine.max_num_active_reqs = 1
    engine._spf_max_wait = 60
    submit(engine, "old", 8192)
    engine._spf_arrivals["old"] = (8192, 0, -61)
    for idx in range(5):
        submit(engine, f"short-{idx}", 700)
        engine._spf_arrivals[f"short-{idx}"] = (700, 0, -1)
    clock = SimpleNamespace(monotonic=lambda: 0, time_ns=lambda: 0)
    with patch.object(scheduler, "time", clock):
        counts = engine.schedule().num_scheduled_tokens
    assert counts == {"old": 8192}


def test_slot_cap_reserves_admission_slot_under_small_short_traffic():
    engine = fixture()
    engine.scheduler_config.max_num_seqs = 4
    engine.max_num_running_reqs = 4
    engine.max_num_active_reqs = 4
    engine._spf_max_wait = 60
    submit(engine, "old", 4096)
    engine._spf_arrivals["old"] = (4096, 0, -61)
    for idx in range(6):
        submit(engine, f"tiny-{idx}", 512)
        engine._spf_arrivals[f"tiny-{idx}"] = (512, 0, -1)
    clock = SimpleNamespace(monotonic=lambda: 0, time_ns=lambda: 0)
    with patch.object(scheduler, "time", clock):
        counts = engine.schedule().num_scheduled_tokens
    assert "old" in counts
    assert len(counts) == 4
    assert counts["old"] == 4096


def test_consecutive_non_admission_promotes_to_head_and_blocks_overtaking(monkeypatch):
    engine = fixture()
    engine.scheduler_config.max_num_seqs = 4
    engine.max_num_running_reqs = 4
    engine.max_num_active_reqs = 4
    engine._spf_max_wait = 60
    submit(engine, "old", 4096)
    engine._spf_arrivals["old"] = (4096, 0, -61)
    for idx in range(5):
        submit(engine, f"short-{idx}", 512)
        engine._spf_arrivals[f"short-{idx}"] = (512, 0, -1)

    clock = SimpleNamespace(monotonic=lambda: 0, time_ns=lambda: 0)
    orders = []
    step = {"count": 0}
    # Patch Core admission, keeping the shared _PrefillPolicy under test.
    real_schedule = scheduler.Scheduler.schedule

    def controlled_schedule(self, throttle_prefills=False):
        orders.append([req.request_id for req in self.waiting])
        idx = step["count"]
        step["count"] += 1
        if idx == 0:
            admitted = {}
            for _ in range(3):
                req = self.waiting.popleft()
                admitted[req.request_id] = req.num_prompt_tokens
            return SimpleNamespace(num_scheduled_tokens=admitted, scheduled_new_reqs=[])
        if idx == 1:
            return SimpleNamespace(num_scheduled_tokens={}, scheduled_new_reqs=[])
        return real_schedule(self, throttle_prefills)

    monkeypatch.setattr(scheduler.Scheduler, "schedule", controlled_schedule)
    with patch.object(scheduler, "time", clock):
        out0 = engine.schedule()
        assert "old" not in out0.num_scheduled_tokens
        assert engine._spf_aged_misses.get("old") == 1
        out1 = engine.schedule()
        assert orders[1][0] == "old"
        assert not out1.num_scheduled_tokens
        assert engine._spf_aged_misses.get("old") == 2
        out2 = engine.schedule()
    assert orders[2] == ["old"]
    assert "old" in out2.num_scheduled_tokens
    assert "old" not in engine._spf_aged_misses


def test_off_switch_matches_native_fcfs_strictly():
    engine = fixture()
    engine._spf = False
    submit_native = lambda ident, size: engine.add_request(
        __import__("test_dsa_cache_pools").request(ident, size))
    submit_native("long", 6000)
    submit_native("short", 512)
    assert not engine._spf_arrivals
    counts = engine.schedule().num_scheduled_tokens
    assert list(counts.items()) == [("long", 6000), ("short", 512)]
    engine.finish_requests(["long", "short"], RequestStatus.FINISHED_ABORTED)
    assert not engine._spf_arrivals
    assert not engine._spf_aged_misses
