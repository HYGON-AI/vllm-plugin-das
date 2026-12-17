# SPDX-License-Identifier: Apache-2.0
"""Initial MTP verification after an asynchronous Step5 KV import."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorScheduler,
)
from vllm_hcu.patch.platform.framework_opt import patch_scheduler


def _scheduler(monkeypatch, kind, *, model="step5", depth=3, v2=True, budget=512,
               threshold=0, batched=512, draft_slots=0):
    # Exercise Core's real counter updates, including AsyncScheduler's
    # output placeholders, without constructing device-backed workers.
    monkeypatch.setattr(Scheduler, "_update_after_schedule", Scheduler._update_after_schedule)
    patch_scheduler._install_pp_spec_decode_cadence(Scheduler)
    sched = object.__new__(kind)
    sched.use_v2_model_runner, sched.use_pp = v2, False
    sched.num_prefill_lookahead = sched.num_spec_tokens = depth
    sched.max_num_scheduled_tokens = budget
    sched.scheduler_config = NS(long_prefill_token_threshold=threshold, max_num_batched_tokens=batched)
    sched.vllm_config = NS(speculative_config=NS(max_num_new_slots_for_drafting=draft_slots))
    sched.defer_block_free = sched.enable_return_routed_experts = False
    sched.current_step = sched.pp_size = sched.num_sampled_tokens_per_step = 1
    sched._inflight_prefills = set()
    sched.requests = {
        rid: Mock(num_computed_tokens=1, num_in_flight_tokens=0, num_tokens=2,
                  num_output_placeholders=0, use_structured_output=False)
        for rid in ("new", "other")
    }
    config = NS(
        model_config=NS(hf_config=NS(model_type=model)),
        kv_transfer_config=NS(kv_role="kv_consumer", kv_connector="MooncakeConnector"),
        cache_config=NS(block_size=64),
        scheduler_config=NS(max_num_seqs=4, disable_hybrid_kv_cache_manager=True),
    )
    connector = sched.connector = object.__new__(MooncakeConnector)
    connector.connector_scheduler = MooncakeConnectorScheduler(
        config, "d", NS(kv_cache_groups=[], has_mamba_layers=False),
    )
    if model == "step5":
        connector.connector_scheduler._imports["new"] = set()
    connector._bind_step5_kv_admission(sched)
    return sched


@pytest.mark.parametrize("budget,threshold", [(1, 0), (2, 0), (512, 1), (512, 2)])
def test_impossible_mtp_prefill_budget_fails_before_admission(monkeypatch, budget, threshold):
    with pytest.raises(ValueError, match="prefill lookahead"):
        _scheduler(monkeypatch, Scheduler, budget=budget, threshold=threshold)
    _scheduler(monkeypatch, Scheduler, model="other", budget=budget, threshold=threshold)


@pytest.mark.parametrize("batched,draft_slots", [(2, 0), (3, 1)])
def test_mtp_lookahead_honors_input_slots_even_with_larger_schedule(monkeypatch, batched, draft_slots):
    with pytest.raises(ValueError, match="prefill lookahead"):
        _scheduler(monkeypatch, Scheduler, batched=batched, draft_slots=draft_slots)
    _scheduler(monkeypatch, Scheduler, batched=batched + 1, draft_slots=draft_slots)


def _step(scheduler, *, new=False, drafts=3, preempted=False):
    out = SchedulerOutput.make_empty()
    if new:
        out.scheduled_new_reqs = [NS(req_id="new")]
    if preempted:
        out.preempted_req_ids = {"new"}
    shared = [-1] * drafts
    out.num_spec_tokens_to_schedule = 3
    out.scheduled_spec_decode_tokens = dict.fromkeys(("new", "other"), shared) if drafts else {}
    out.num_scheduled_tokens = dict.fromkeys(("new", "other"), drafts + 1)
    out.total_num_scheduled_tokens = 2 * (drafts + 1)
    scheduler._update_after_schedule(out)
    assert shared == [-1] * drafts
    assert out.num_scheduled_tokens["other"] == drafts + 1
    assert out.total_num_scheduled_tokens == sum(out.num_scheduled_tokens.values())
    return out


@pytest.mark.parametrize("kind", [Scheduler, AsyncScheduler])
def test_imported_mtp_never_uses_a_previous_requests_draft_history(monkeypatch, kind):
    scheduler = _scheduler(monkeypatch, kind)
    req = scheduler.requests["new"]
    history = 0
    for i, (drafts, expected) in enumerate([(3, 0), (3, 2), (3, 3), (0, 0), (3, 2), (3, 3)]):
        before = (req.num_computed_tokens, req.num_in_flight_tokens, req.num_output_placeholders)
        out = _step(scheduler, new=i == 0, drafts=drafts)
        scheduler.connector.connector_scheduler._imports.clear()
        count = len(out.scheduled_spec_decode_tokens.get("new", ()))
        assert count == expected
        assert out.num_scheduled_tokens["new"] == count + 1
        assert req.num_computed_tokens - before[0] == count + 1
        assert req.num_in_flight_tokens - before[1] == count + 1
        if kind is AsyncScheduler:
            assert req.num_output_placeholders - before[2] == count + 1
        # Worst case: every proposal is rejected. A re-prefill may read
        # only the previous step's locally cached draft rows.
        replay = max(0, count - 1)
        assert replay <= history
        history = min(2, 1 + replay)
    _step(scheduler, drafts=0)
    assert _step(scheduler, preempted=True).num_scheduled_tokens["new"] == 4


@pytest.mark.parametrize("kwargs", [{"model": "other"}, {"depth": 1}, {"v2": False}])
def test_import_warmup_is_scoped_to_step5_v2_multi_module(monkeypatch, kwargs):
    scheduler = _scheduler(monkeypatch, Scheduler, **kwargs)
    assert _step(scheduler, new=True).num_scheduled_tokens["new"] == 4
