from unittest.mock import patch

import pytest

from hcu_vllm_das import dsa_cache_scheduler as sched
from test_dsa_cache_pools import scheduler_for, request
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import RequestStatus


def test_standalone_spf_requires_layer_split(monkeypatch):
    monkeypatch.setenv("AX_TRA155_SPF", "1")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    engine = scheduler_for(False, False)
    assert engine._spf
    assert engine._spf_max_wait == 90
    with patch.object(sched, "layer_split_enabled", return_value=False):
        engine = scheduler_for(False, False)
    assert not engine._spf
    assert engine._spf_max_wait == 0


def test_arrival_uses_cached_prefix_and_is_removed_on_admission(monkeypatch):
    engine = scheduler_for(False, False, caching=True)
    engine._spf = True
    manager = engine.kv_cache_manager
    req = request("cached", 1024)
    req.block_hashes = [bytes([index]) for index in range(16)]
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 768, 0)) as lookup:
        engine.add_request(req)
        lookup.assert_called_once_with(req.block_hashes, 1023)
    assert engine._spf_arrivals["cached"][:2] == (1024, 768)
    engine.schedule()
    assert "cached" not in engine._spf_arrivals


def fixture():
    obj = scheduler_for(False, False)
    obj._spf = True
    return obj


def submit(obj, ident, size):
    req = request(ident, size)
    obj.add_request(req)
    obj._spf_arrivals[ident] = (size, 0, 0)
    return req


def test_ongoing_chunk_leaves_room_for_short():
    obj = fixture()
    config = obj.scheduler_config
    submit(obj, "long", 15872)
    assert obj.schedule().num_scheduled_tokens == {"long": 8192}
    submit(obj, "short", 761)
    second = obj.schedule()
    assert second.num_scheduled_tokens == {"long": 7424, "short": 761}
    assert obj.scheduler_config is config
    assert config.long_prefill_token_threshold == 0
    obj.finish_requests(["short"], RequestStatus.FINISHED_STOPPED)
    assert obj.schedule().num_scheduled_tokens == {"long": 256}


def test_sorted_and_stable():
    obj = fixture()
    submit(obj, "long", 15040)
    submit(obj, "one", 700)
    submit(obj, "two", 700)
    output = obj.schedule()
    assert list(output.num_scheduled_tokens.items()) == [("one", 700), ("two", 700), ("long", 6792)]


def test_legacy_path():
    obj = fixture()
    obj._spf = False
    submit(obj, "long", 15040)
    submit(obj, "small", 700)
    assert obj.schedule().num_scheduled_tokens == {"long": 8192}


def test_hot_range_and_replay_cost():
    large = request("large", 15872)
    hot = request("hot", 15200)
    active = request("active", 15872)
    active.status = RequestStatus.RUNNING
    active.num_computed_tokens = 4096
    plan = sched._spf_plan(FCFSRequestQueue([large, hot]), [active],
                           {"large": (15872, 0), "hot": (15200, 14976)}, 8192, 5, 128, 64)
    assert plan == ([hot, large], 7744, 389)


@pytest.mark.parametrize("guard", ["priority", "preempted", "unknown", "computed", "deferred", "blocked"])
def test_no_overtaking_special_work(guard):
    obj = fixture()
    old = submit(obj, "head", 14080)
    submit(obj, "new", 64)
    if guard == "priority":
        old.priority = 1
    elif guard == "preempted":
        old.status = RequestStatus.PREEMPTED
    elif guard == "unknown":
        obj._spf_arrivals.pop("head")
    elif guard == "computed":
        old.num_computed_tokens = 64
    elif guard == "deferred":
        obj.deferred_waiting.add("deferred")
    else:
        obj.kv_holding_waiting.add_request(request("hold", 64))
    with patch.object(sched.Scheduler, "schedule", lambda self, flag: list(self.waiting)):
        assert obj.schedule()[0] is old


def test_restoration_on_failure():
    obj = fixture()
    config = obj.scheduler_config
    first = submit(obj, "large", 14336)
    second = submit(obj, "short", 384)
    with patch.object(sched.Scheduler, "schedule", side_effect=RuntimeError("interruption")):
        with pytest.raises(RuntimeError, match="interruption"):
            obj.schedule()
    assert list(obj.waiting) == [first, second]
    assert obj.scheduler_config is config


def test_reserve_is_bounded():
    obj = fixture()
    active = submit(obj, "active", 16320)
    assert obj.schedule().num_scheduled_tokens == {"active": 8192}
    for index in range(10):
        submit(obj, f"short-{index}", 1024)
    output = obj.schedule()
    assert output.num_scheduled_tokens["active"] == 4096
    assert sum(output.num_scheduled_tokens.values()) == 8192
    assert active.num_computed_tokens == 12288


def test_finish_requests_cleans_waiting_arrivals_and_misses_all_forms(monkeypatch):
    obj = scheduler_for(False, False, caching=True)
    obj._spf = True
    monkeypatch.setattr(obj.kv_cache_manager.coordinator, "find_longest_cache_hit",
                        lambda *a: (None, 128, None))
    for ident in ("a", "b", "c", "d"):
        req = request(ident, 1024)
        req.block_hashes = [ident]
        obj.add_request(req)
        obj._spf_aged_misses[ident] = 1
    assert set(obj._spf_arrivals) == {"a", "b", "c", "d"}
    obj.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert "a" not in obj._spf_arrivals and "a" not in obj._spf_aged_misses
    obj.finish_requests((x for x in ("b",)), RequestStatus.FINISHED_ABORTED)
    assert "b" not in obj._spf_arrivals and "b" not in obj._spf_aged_misses
    assert {"c", "d"}.issubset(obj._spf_arrivals)
    obj.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert not obj._spf_arrivals
    assert not obj._spf_aged_misses


def test_arrival_cap_prunes_stale_entries_before_active_waiting(monkeypatch):
    obj = scheduler_for(False, False, caching=True)
    obj._spf = True
    monkeypatch.setattr(obj.kv_cache_manager.coordinator, "find_longest_cache_hit",
                        lambda *a: (None, 0, None))
    for idx in range(4096):
        obj._spf_arrivals[f"stale-{idx}"] = (512, 0, idx)
    old_wait = request("old-wait", 2048)
    old_wait.block_hashes = ["old-wait"]
    obj.add_request(old_wait)
    assert len(obj._spf_arrivals) == 1
    assert "old-wait" in obj._spf_arrivals
    assert "stale-0" not in obj._spf_arrivals


def test_reused_request_id_without_prefix_lookup_clears_stale_arrival(monkeypatch):
    obj = scheduler_for(False, False, caching=False)
    obj._spf = True
    obj._spf_arrivals["dup"] = (8192, 0, -500)
    obj._spf_aged_misses["dup"] = 2
    req = request("dup", 1024)
    obj.add_request(req)
    size, hit, arrival = obj._spf_arrivals["dup"]
    assert (size, hit) == (1024, 0)
    assert arrival > -500
    assert "dup" not in obj._spf_aged_misses


@pytest.mark.parametrize("caching", [False, True])
def test_partial_block_keeps_mixed_queue_in_spf(monkeypatch, caching):
    obj = scheduler_for(False, False, caching=caching)
    obj._spf = True
    manager = obj.kv_cache_manager
    long, short = request("long", 15040), request("short", 32)
    long.block_hashes = [b"full"]
    short.block_hashes = []
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: caching)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 0, 0)) as lookup:
        obj.add_request(long)
        obj.add_request(short)
        if caching:
            lookup.assert_called_once_with(long.block_hashes, long.num_tokens - 1)
        else:
            lookup.assert_not_called()
    assert obj._spf_arrivals["short"][:2] == (32, 0)
    assert obj._spf_arrivals["long"][:2] == (15040, 0)
    plan = sched._plan_spf(obj.waiting, [], obj._spf_observations(), 8192, 0, 0, 64)
    assert [req.request_id for req in plan[0]] == ["short", "long"]


def test_evicted_prefix_loses_short_priority_without_resetting_age(monkeypatch):
    engine = fixture()
    manager = engine.kv_cache_manager
    submit(engine, "long", 65536)
    submit(engine, "short", 512)
    engine.waiting[0].block_hashes = [b"old"]
    engine._spf_arrivals["long"] = (65536, 65472, 123.)
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 0, 0)) as lookup:
        observed = engine._spf_observations()
    lookup.assert_called_once_with([b"old"], 65535)
    assert observed["long"] == (65536, 0, 123.)
    plan = sched._plan_spf(engine.waiting, [], observed, 32768, 0, 0, 64)
    assert [req.request_id for req in plan[0]] == ["short", "long"]


def test_prefix_refresh_is_bounded_and_prioritizes_oldest(monkeypatch):
    engine = fixture()
    for idx in range(12):
        submit(engine, str(idx), 65536)
        engine.waiting[-1].block_hashes = [str(idx)]
        engine._spf_arrivals[str(idx)] = (65536, 64000 + 64 * idx, idx)
    manager = engine.kv_cache_manager
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 512, 0)) as lookup:
        observed = engine._spf_observations()
    assert lookup.call_count == 8
    assert observed["0"] == (65536, 512, 0)
    assert observed["1"] == (65536, 0, 1)
    assert engine._spf_arrivals["1"] == (65536, 64064, 1)
