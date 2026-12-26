# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage of the overloaded continuation path."""
from math import ceil
from types import SimpleNamespace as Obj
from unittest.mock import patch

import pytest
from test_spf_slo import add, engine, plugin, PrefillSLO, RequestStatus


def run(*, count=4, oldest=110, medium=20000, wait=5, retry=False,
        enabled=True, stale=None, room=4, active=38000, allow=True,
        oldest_size=50000, replay=0):
    s = PrefillSLO(balance=enabled)
    s.begin(200)
    q = plugin.FCFSRequestQueue()
    obs = {}

    def enqueue(k, size, age, hit=0):
        q.append(Obj(request_id=k, status=RequestStatus.WAITING, priority=0,
                     num_computed_tokens=0, resumable=False, mm_features=None))
        obs[k] = (size + hit, hit, 200-age)

    for i in range(count):
        enqueue(str(i), oldest_size if not i else 50000, oldest-i)
    enqueue("short", 1024, 1)
    enqueue("medium", medium, wait, 4096)
    known = obs.copy()
    if stale is not None:
        n, h, t = known[stale]
        known[stale] = (n, h+64, t)
    a = Obj(status=RequestStatus.RUNNING, priority=0, resumable=False,
            num_output_tokens=0, num_prompt_tokens=active+32768,
            num_computed_tokens=32768, mm_features=None)
    with patch.object(plugin.time, "monotonic", return_value=200):
        result = plugin._plan_spf(
            q, [a], obs, 32768, 5, replay, 64, 90, req_slots=room,
            misses={"0": 1} if retry else {}, allow_medium=allow,
            known_hits=known, use_slack=True, fair=True, cohort=True, slo=s)
    return result, s.stats["balance"]


def test_fills_only_residual_medium_capacity():
    (order, cap, reserved, protected), count = run(replay=128)
    assert count == 1 and protected is None
    assert [r.request_id for r in order] == ["short", "medium"]
    assert reserved == 1024+5+20032+128+5
    assert cap % 64 == 0 and cap >= 8192 and cap+reserved+5 <= 32768
    assert ceil((38000-cap)/32768) == 1


@pytest.mark.parametrize("opts", [
    dict(count=3), dict(oldest=150), dict(allow=False), dict(retry=True),
    dict(stale="0"), dict(stale="medium"), dict(stale="short"), dict(room=1),
    dict(active=55000), dict(wait=18), dict(oldest_size=21000),
    dict(medium=24000), dict(medium=23000, replay=1024),
])
def test_fallback_matches_previous_plan(opts):
    new, count = run(**opts)
    assert not count
    assert new == run(enabled=False, **opts)[0]


def test_real_scheduler_restores_and_cools_down():
    e = engine()
    e._spf_slo = PrefillSLO(balance=True)
    add(e, "active", 104000, 30)
    assert e.schedule().num_scheduled_tokens == {"active": 32768}
    for i in range(4):
        add(e, str(i), 48000, 110-i)
    add(e, "medium", 20000, 3)
    add(e, "short", 1024, 1)
    queue = tuple(e.waiting)
    with patch.object(plugin.Scheduler, "schedule", side_effect=RuntimeError("test")):
        with pytest.raises(RuntimeError, match="test"):
            e.schedule()
    assert tuple(e.waiting) == queue and e._spf_running_limit is None
    result = e.schedule().num_scheduled_tokens
    assert result == {"active": 11712, "short": 1024, "medium": 20000}
    assert [r.request_id for r in e.waiting] == ["0", "1", "2", "3"]
    assert e._spf_running_limit is None and e._spf_next_medium > e.current_step
    e.finish_requests(["short", "medium"], RequestStatus.FINISHED_STOPPED)
    add(e, "other", 20000, 4)
    assert e.schedule().num_scheduled_tokens == {"active": 32768}


def test_enable_only_in_explicit_mode(monkeypatch):
    from test_spf_port import big_scheduler
    for key in ("AX_TRA155_SPF", "AX_SPF_MEDIUM_SLOT", "AX_SPF_SLACK",
                "AX_SPF_FAIR", "AX_SPF_COHORT", "AX_SPF_SLO"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    monkeypatch.delenv("AX_SPF_BALANCE", raising=False)
    assert not big_scheduler(False, False)._spf_slo.balance
    monkeypatch.setenv("AX_SPF_BALANCE", "1")
    assert big_scheduler(False, False)._spf_slo.balance
    monkeypatch.setenv("AX_SPF_SLO", "0")
    assert big_scheduler(False, False)._spf_slo is None


def test_continuation_bounds_across_pages_and_replay():
    hits = 0
    for rem in (32769, 40959, 40960, 40961, 44928, 49024, 49152, 65536, 98305):
        for charge in (16384, 16385, 20032, 23040, 23551, 24576):
            for replay in (0, 128, 1024):
                (order, cap, reserved, _), count = run(
                    active=rem, medium=charge, replay=replay)
                if not count:
                    continue
                hits += 1
                assert 8192 <= cap < 16384 and cap % 64 == 0
                assert cap + reserved + 5 <= 32768
                assert reserved >= 1024 + charge + replay + 10
                assert ceil((rem - cap)/32768) == ceil(rem/32768)-1
                assert len({r.request_id for r in order}) == len(order)
    assert hits > 30
