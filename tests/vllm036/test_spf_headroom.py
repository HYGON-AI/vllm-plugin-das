# SPDX-License-Identifier: Apache-2.0
"""CPU checks for continuation-aware deadline predictions."""
from types import SimpleNamespace

import pytest
from test_spf_port import big_scheduler
from test_spf_slo import PrefillSLO, plan, plugin


def candidate():
    return PrefillSLO(balance=True, headroom=True)


@pytest.mark.parametrize("work,extra", [
    (1, 0), (32768, 0), (32769, 0), (4*32768, 0),
    (4*32768+1, 4), (8*32768, 7),
])
def test_only_prediction_changes(work, extra):
    old = PrefillSLO(balance=True)
    new = candidate()
    for policy in (old, new):
        policy.begin(100)
        policy.observe(102, 32768, [83, 83.1, 100])
        policy.begin(102)
    assert old.recent == new.recent and old.late == new.late == 1
    assert old.step_s == new.step_s == 1.125
    assert old.slack(90, work)-new.slack(90, work) == extra*new.step_s/8


def decide(policy, wait, stale=False):
    policy.begin(100)
    jobs = [(n, n, SimpleNamespace(request_id=name))
            for n, name in [(32768, "late"), (5*32768, "long")]]
    arrivals = {"late": (32768, 0, 60), "long": (5*32768, 0, 100-wait)}
    known = arrivals.copy()
    if stale:
        known.pop("long")
    policy.rescue(jobs, arrivals, known, 32768, 2)
    return [r.request_id for _, _, r in jobs]


def test_five_step_deadline_and_fallback():
    original = ["late", "long"]
    promoted = ["long", "late"]
    # Running now would still miss the forecast at equality.
    s = candidate()
    assert decide(PrefillSLO(balance=True), 13.5) == promoted
    assert decide(s, 13.5) == original
    assert s.stats["headroom_crossings"] == 1
    assert decide(candidate(), 13.49) == promoted
    # Waiting behind another job would put this prompt at risk.
    assert decide(PrefillSLO(balance=True), 12.5) == original
    assert decide(candidate(), 12.5) == promoted
    assert decide(candidate(), 12.5, stale=True) == original


def test_preserve_short_prefix_and_cooldown():
    s = candidate()
    assert [plan(slo=s)[0][1] for _ in range(3)] == ["viable", "viable", "late"]
    for kw in [dict(stale=True), dict(req_slots=1), dict(retries=True),
               dict(age=88), dict(fresh=18)]:
        assert plan(slo=candidate(), **kw)[0] == ["short", "late", "viable"]
    assert plan(slo=candidate(), age=90)[1] == "late"


def test_opt_in(monkeypatch):
    for key in ("AX_TRA155_SPF", "AX_SPF_MEDIUM_SLOT", "AX_SPF_SLACK",
                "AX_SPF_FAIR", "AX_SPF_COHORT", "AX_SPF_SLO", "AX_SPF_BALANCE"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda _: True)
    monkeypatch.delenv("AX_SPF_HEADROOM", raising=False)
    assert not big_scheduler(False, False)._spf_slo.headroom
    monkeypatch.setenv("AX_SPF_HEADROOM", "1")
    assert big_scheduler(False, False)._spf_slo.headroom
    monkeypatch.setenv("AX_SPF_SLO", "0")
    assert big_scheduler(False, False)._spf_slo is None
