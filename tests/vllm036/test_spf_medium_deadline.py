# SPDX-License-Identifier: Apache-2.0
"""CPU regression coverage of the opt-in PD64 continuation policy."""
from math import ceil
from types import SimpleNamespace as Obj
from unittest.mock import patch

import pytest
from test_spf_slo import PrefillSLO, RequestStatus, add, engine, plugin


def policy(enabled=True, samples=240):
    s = PrefillSLO(balance=True, headroom=True, medium=enabled)
    s.begin(199)
    s.observe(200, 32768, [198] * samples)
    s.begin(200)
    return s


def plan(*, enabled=True, samples=240, remaining=38000, age=100, oldest=70000,
         wait=13, room=3, stale=None, retry=False, allow=True, slots=0,
         medium=22834, replay=128, short=1024, fair=True, cohort=True,
         slack=True, headroom=True, balance=True, running=True):
    s = policy(enabled, samples)
    s.headroom = headroom
    s.balance = balance
    obs = {}
    q = plugin.FCFSRequestQueue()
    for rid, size, delay in (("old", oldest, age), ("late", 17000, 30),
                             ("small", short, 1), ("young", 18000, 2),
                             ("viable", medium, wait)):
        q.append(Obj(request_id=rid, status=RequestStatus.WAITING, priority=0,
                     num_computed_tokens=0, resumable=False, mm_features=None))
        obs[rid] = (size + 4096, 4096, 200 - delay)
    known = obs.copy()
    if stale:
        n, h, t = known[stale]
        known[stale] = (n, h + 64, t)
    active = Obj(status=RequestStatus.RUNNING, priority=0, resumable=False,
                 num_output_tokens=0, num_prompt_tokens=remaining + 32768,
                 num_computed_tokens=32768, mm_features=None)
    with patch.object(plugin.time, "monotonic", return_value=200):
        result = plugin._plan_spf(
            q, [active] if running else [], obs, 32768, slots, replay, 64, 90,
            req_slots=room, misses={"old": 1} if retry else {},
            allow_medium=allow, known_hits=known, use_slack=slack,
            fair=fair, cohort=cohort, slo=s)
    return result, s.stats["medium_plans"]


def _request_ids(order):
    return tuple(req.request_id for req in order)


def _plan_signature(result):
    if result is None:
        return None
    order, cap, reserved, protected = result
    return _request_ids(order), cap, reserved, protected


def test_w5_medium_at_risk_first():
    (order, cap, reserved, protected), plans = plan()
    assert plans == 1 and protected is None
    assert [r.request_id for r in order] == ["small", "viable"]
    assert reserved == 1024 + 22848 + 2 * 128
    assert cap == 32768 - reserved
    assert _request_ids(plan(enabled=False)[0][0]) != _request_ids(order)
    assert plan(age=45)[1] == 1
    assert plan(age=119.99)[1] == 1


@pytest.mark.parametrize("opts", [
    dict(samples=239), dict(age=44), dict(age=120), dict(remaining=32768),
    dict(remaining=65536), dict(remaining=50000), dict(room=1), dict(room=0),
    dict(stale="old"), dict(stale="small"), dict(retry=True), dict(allow=False),
    dict(oldest=19000), dict(short=16000), dict(fair=False), dict(cohort=False),
    dict(slack=False), dict(headroom=False), dict(balance=False), dict(running=False),
])
def test_falls_back_to_headroom(opts):
    new, plans = plan(**opts)
    assert not plans
    assert _plan_signature(new) == _plan_signature(plan(enabled=False, **opts)[0])


@pytest.mark.parametrize("opts", [dict(stale="viable"), dict(wait=18),
                                  dict(medium=28723), dict(medium=27000)])
def test_skip_unverified_late_or_oversize(opts):
    (order, _, _, _), plans = plan(**opts)
    assert plans == 1
    assert [x.request_id for x in order] == ["small", "young"]


def test_tail_rounding_bounded_across_pages():
    count = 0
    for rem in (32769, 36864, 36865, 38000, 40961, 43000, 49152, 65536, 98305):
        for miss in (16385, 20000, 22834, 24600, 27136, 28723):
            for slots in (0, 5):
                (order, cap, reserved, _), plans = plan(
                    remaining=rem, medium=miss, slots=slots)
                if not plans:
                    continue
                count += 1
                assert len(order) == 2
                assert cap >= 4096 and cap % 64 == 0
                assert cap + reserved + slots <= 32768
                assert ceil((rem - cap) / 32768) == ceil(rem / 32768) - 1
    assert count > 45


def test_scheduler_restores_after_exception_and_cools_down(capsys):
    e = engine()
    e._spf_slo = policy()
    now = plugin.time.monotonic()
    e._spf_slo.recent.clear()
    e._spf_slo.observe(now, 1, [now - 1] * 240)
    add(e, "active", 104000, 30)
    assert e.schedule().num_scheduled_tokens == {"active": 32768}
    add(e, "old", 48000, 100)
    add(e, "late", 17000, 30)
    add(e, "viable", 22834, 13)
    add(e, "small", 1024, 1)
    queue = tuple(e.waiting)
    with patch.object(plugin.Scheduler, "schedule", side_effect=RuntimeError("test")):
        with pytest.raises(RuntimeError, match="test"):
            e.schedule()
    assert tuple(e.waiting) == queue and e._spf_running_limit is None
    plans = e._spf_slo.stats["medium_plans"]
    grant = e.schedule().num_scheduled_tokens
    assert grant["viable"] == 22834 and grant["small"] == 1024
    assert 4096 <= grant["active"] and sum(grant.values()) <= 32768
    assert e._spf_slo.stats["medium_plans"] == plans + 1
    assert e._spf_running_limit is None
    assert e._spf_next_medium == e.current_step + 5
    assert "AX_" not in capsys.readouterr().out
    e.finish_requests(["small", "viable"], RequestStatus.FINISHED_STOPPED)
    add(e, "next", 19000, 3)
    assert e.schedule().num_scheduled_tokens == {"active": 32768}


def test_requires_explicit_switch(monkeypatch):
    from test_spf_port import big_scheduler
    for key in ("AX_TRA155_SPF", "AX_SPF_MEDIUM_SLOT", "AX_SPF_SLACK",
                "AX_SPF_FAIR", "AX_SPF_COHORT", "AX_SPF_SLO",
                "AX_SPF_BALANCE", "AX_SPF_HEADROOM"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    monkeypatch.delenv("AX_SPF_MEDIUM_DEADLINE", raising=False)
    assert not big_scheduler(False, False)._spf_slo.medium
    monkeypatch.setenv("AX_SPF_MEDIUM_DEADLINE", "1")
    assert big_scheduler(False, False)._spf_slo.medium
