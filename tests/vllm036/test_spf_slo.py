# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as Obj
from unittest.mock import patch

import pytest
from test_spf_port import big_scheduler, plugin, RequestStatus, submit
from vllm.v1.outputs import ModelRunnerOutput

from hcu_vllm_das.agentx_slo import PrefillSLO


def plan(age=40, fresh=15.5, req_slots=4, stale=False, retries=False, slo=None):
    arrivals = {}
    waiting = plugin.FCFSRequestQueue()
    for key, size, wait in (("late", 40000, age), ("short", 1024, 1),
                            ("viable", 64000, fresh)):
        waiting.append(Obj(request_id=key, status=RequestStatus.WAITING, priority=0,
                           num_computed_tokens=0, resumable=False, mm_features=None))
        arrivals[key] = (size, 0, 100-wait)
    known = dict(arrivals)
    if stale:
        known["viable"] = (64000, 63000, 100-fresh)
    if slo is not None:
        slo.begin(100)
    with patch.object(plugin.time, "monotonic", return_value=100):
        order, _, _, protected = plugin._plan_spf(
            waiting, [], arrivals, 32768, 5, 0, 64, 90, req_slots=req_slots,
            misses={"late": 2} if retries else {}, known_hits=known, slo=slo)
    return [r.request_id for r in order], protected


def test_deadline_only_at_real_boundary_with_certified_hits():
    original = ["short", "late", "viable"]
    assert plan() == (original, None)
    s = PrefillSLO()
    better = ["short", "viable", "late"]
    assert plan(slo=s) == (better, None)
    assert plan(slo=s) == (better, None)
    assert plan(slo=s) == (original, None)
    for options in [dict(age=88), dict(stale=True), dict(req_slots=1),
                    dict(fresh=17), dict(fresh=4), dict(age=1), dict(retries=True)]:
        assert plan(slo=PrefillSLO(), **options) == (original, None)
    assert plan(age=90, slo=s)[1] == "late"
    assert plan(age=95, retries=True, slo=s) == (["late"], "late")


def test_rolling_feedback_and_non_full_step():
    s = PrefillSLO()
    s.begin(100)
    s.observe(102, 32768, [80]*3 + [99]*29)
    assert s.pressure and s.step_s == 1.125
    assert plan(slo=s, fresh=4)[0][1] == "viable"
    s.begin(222)
    assert not s.pressure and not s.recent and s.late == 0
    s.observe(224, 512, [])
    assert s.step_s == 1.125


def engine():
    e = big_scheduler(False, False)
    assert e._spf_slo is None
    e._spf = e._spf_medium = e._spf_fair = e._spf_slack = e._spf_cohort = True
    e._spf_max_wait = 90
    e._spf_slo = PrefillSLO()
    return e


def add(e, key, size, age):
    submit(e, key, size)
    e._spf_arrivals[key] = (size, 0, plugin.time.monotonic()-age)


def test_real_scheduler_order_and_abort():
    e = engine()
    add(e, "late", 40000, 40)
    add(e, "fresh", 64000, 15.5)
    add(e, "short", 1024, 1)
    assert e.schedule().num_scheduled_tokens == {"short": 1024, "fresh": 31744}
    assert [r.request_id for r in e.waiting] == ["late"]
    assert set(e._spf_slo.starts) == {"short", "fresh"}
    e.finish_requests(["fresh"], RequestStatus.FINISHED_ABORTED)
    assert set(e._spf_slo.starts) == {"short"}
    e.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert not e._spf_slo.starts and not e._spf_arrivals


@pytest.mark.parametrize("size,allow", [(70000, True), (90000, False)])
def test_real_backfill_does_not_add_continuation_step(size, allow):
    e = engine()
    add(e, "running", size, 40)
    assert e.schedule().num_scheduled_tokens == {"running": 32768}
    add(e, "mid", 20000, 17)
    add(e, "short", 1024, 1)
    result = e.schedule().num_scheduled_tokens
    assert (result.get("mid") == 20000) == allow
    assert result["short"] == 1024 and sum(result.values()) <= 32768
    assert result["running"] >= size-65536
    assert getattr(e, "_spf_running_limit", None) is None


def test_core_first_token_only_once():
    e = engine()
    e.vllm_config.watermark_config = None
    e.structured_output_manager.accept_tokens = lambda *args, **kwargs: True
    add(e, "long", 40000, 25)
    for sampled, count in [([], 0), ([33], 1), ([34], 1)]:
        out = e.schedule()
        e.update_from_output(out, ModelRunnerOutput(
            req_ids=["long"], sampled_token_ids=[sampled]))
        assert len(e._spf_slo.recent) == count
    assert e._spf_slo.late == 1 and not e._spf_slo.starts


def test_slo_preset_matches_legacy_and_keeps_overrides(monkeypatch):
    import os

    legacy = dict(AX_TRA155_SPF="1", AX_PREFIX_MODE="probe", AX_TRA158_WAIT_S="90",
                  AX_SPF_MEDIUM_SLOT="1", AX_SPF_SLACK="1", AX_SPF_FAIR="1",
                  AX_SPF_COHORT="1", AX_SPF_SLO="1", AX_SPF_BALANCE="1", AX_SPF_HEADROOM="1")
    switch = "VLLM_HCU_DSV41_SLO_SCHEDULING"
    for name in (*legacy, switch, "AX_SPF_MEDIUM_DEADLINE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    assert not big_scheduler(False, False)._spf

    def settings():
        s = big_scheduler(False, False)
        return (s._spf, s._spf_medium, s._spf_slack, s._spf_fair, s._spf_cohort,
                s._spf_max_wait, s._spf_slo.balance, s._spf_slo.headroom, s._spf_slo.medium)

    with monkeypatch.context() as old:
        for name, value in legacy.items():
            old.setenv(name, value)
        expected = settings()
    monkeypatch.setenv(switch, "1")
    assert settings() == expected == (True, True, True, True, True, 90, True, True, False)
    assert not legacy.keys() & os.environ.keys()
    monkeypatch.setenv("AX_SPF_HEADROOM", "0")
    assert settings()[-3:] == (True, False, False)
    monkeypatch.setenv("AX_TRA158_WAIT_S", "12")
    with pytest.raises(ValueError, match="90s"):
        big_scheduler(False, False)
    monkeypatch.setenv("AX_SPF_SLO", "0")
    assert big_scheduler(False, False)._spf_slo is None
    monkeypatch.setenv("AX_TRA155_SPF", "0")
    assert not big_scheduler(False, False)._spf


def test_slo_preset_checks_role_and_dependencies(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_DSV41_SLO_SCHEDULING", "1")
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: False)
    local = big_scheduler(True, False, caching=True)
    assert local._spf and isinstance(local._spf_slo, PrefillSLO)
    with (patch.object(plugin, "layer_split_enabled", return_value=False),
          pytest.raises(ValueError, match="LayerSplit")):
        big_scheduler(False, False)
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    monkeypatch.setenv("AX_PREFIX_MODE", "off")
    with pytest.raises(ValueError, match="prefix probing"):
        big_scheduler(False, False)
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    monkeypatch.setenv("AX_SPF_COHORT", "0")
    with pytest.raises(ValueError, match="cohort"):
        big_scheduler(False, False)


def test_slo_mode_requires_cohort_and_90s(monkeypatch):
    for key in ("AX_TRA155_SPF", "AX_SPF_MEDIUM_SLOT", "AX_SPF_SLACK",
                "AX_SPF_FAIR", "AX_SPF_COHORT", "AX_SPF_SLO"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("AX_PREFIX_MODE", "probe")
    monkeypatch.setenv("AX_TRA158_WAIT_S", "90")
    monkeypatch.setattr(plugin, "is_layer_split_mooncake_producer", lambda cfg: True)
    assert isinstance(big_scheduler(False, False)._spf_slo, PrefillSLO)
    monkeypatch.setenv("AX_TRA158_WAIT_S", "12")
    with pytest.raises(ValueError, match="AX_SPF_SLO"):
        big_scheduler(False, False)


def test_no_new_cache_probes_on_long_queue(monkeypatch):
    e = engine()
    for i in range(12):
        key = str(i)
        req = submit(e, key, 40000+i*64)
        req.block_hashes = [bytes([i])*16]
        e._spf_arrivals[key] = (req.num_prompt_tokens, 128, plugin.time.monotonic())
    manager = e.kv_cache_manager
    monkeypatch.setattr(manager, "prefix_cache_lookup_enabled", lambda req: True)
    with patch.object(manager.coordinator, "find_longest_cache_hit",
                      return_value=(None, 128, 0)) as lookup:
        observed = e._spf_observations()
    assert lookup.call_count == 8
    assert observed["11"][1] == 0 and e._spf_arrivals["11"][1] == 128


def test_live_arrivals_survive_large_queue_and_repeated_refills():
    from test_dsa_cache_pools import request

    e = engine()
    for i in range(4096):
        e.add_request(request(str(i), 128))
    oldest = e._spf_arrivals["0"]
    e._spf_aged_misses["0"] = 1
    for i in range(3):
        rid = f"short-{i}"
        e.add_request(request(rid, 20))
        assert len(e.waiting) == len(e._spf_arrivals) == 4097
        assert e._spf_arrivals["0"] == oldest and e._spf_aged_misses["0"] == 1
        plan = plugin._plan_spf(e.waiting, [], e._spf_observations(), 32768, 0, 0, 64, 90)
        assert plan[0][0].request_id == rid
        e.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        assert rid not in e._spf_arrivals

    started = plugin.time.monotonic() - 100
    e._spf_arrivals["0"] = (128, 0, started)
    e._spf_aged_misses["0"] = 2
    e.add_request(request("short", 20))
    assert e.schedule().num_scheduled_tokens == {"0": 128}
    assert e._spf_slo.starts["0"] == started
    assert "0" not in e._spf_aged_misses
    e.finish_requests("0", RequestStatus.FINISHED_ABORTED)
    assert "0" not in e._spf_slo.starts
    e.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert not e._spf_arrivals and not e._spf_aged_misses
