# SPDX-License-Identifier: Apache-2.0
"""Initial MTP verification after an asynchronous Step5 KV import."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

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
    sched.dynamic_sd_lookup = None
    sched.max_model_len = 1024
    sched.kv_cache_manager = Mock()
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


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("initial,prompts", [
    ("empty", (1, 1, 1, 1)),
    ("empty", (2, 1, 2, 2)),
    ("skipped", (1, 2)),
    ("prefill", (1, 2)),
    ("decode", (1, 2)),
])
def test_small_threshold_uses_core_scheduled_running_batch(monkeypatch, remote, initial, prompts):
    # Run both Core loops. A waiter enters running immediately, but only
    # requests scheduled by the first loop participate in decode padding.
    sched = _scheduler(monkeypatch, Scheduler, threshold=3)
    sched.connector.connector_scheduler._imports.clear()
    sched.requests.clear()
    sched.waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.skipped_waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.policy = SchedulingPolicy.FCFS
    sched.running = []
    sched._pause_state = PauseState.UNPAUSED
    sched.max_num_running_reqs = 4
    sched.num_lookahead_tokens = 3
    sched.block_size = 64
    sched.num_waiting_for_streaming_input = sched.max_num_encoder_input_tokens = 0
    sched.ec_connector = sched.lora_config = sched.connector_prefix_cache_stats = None
    sched.model_uses_mrope = sched.model_uses_xdrope = sched.is_encoder_decoder = False
    sched.need_mamba_block_aligned_split = sched.needs_kv_cache_zeroing = False
    sched.scheduler_config.enable_chunked_prefill = sched.scheduler_reserve_full_isl = True
    sched.log_stats = False
    sched.kv_cache_config = NS(kv_cache_groups=[])
    sched.encoder_cache_manager = Mock()
    sched.encoder_cache_manager.get_freed_mm_hashes.return_value = []
    sched.encoder_cache_manager.get_manager_metadata.return_value = None
    sched.finished_req_ids, sched.reset_preempted_req_ids = set(), set()
    kv = sched.kv_cache_manager
    kv.block_pool.num_gpu_blocks = 32
    kv.coordinator.get_num_blocks_to_allocate.return_value = 1
    kv.take_boundary_state_offloads.return_value = {}
    kv.take_kv_cache_block_copies.return_value = ([], [])
    kv.get_num_common_prefix_blocks.return_value = []
    kv.get_block_ids.return_value = ([1],)
    kv.get_blocks.return_value.get_block_ids.return_value = ([1],)
    sched._get_local_prefix_cache_hit = lambda req: (kv.empty_kv_cache_blocks, 0, 0, False)
    if initial != "empty":
        active = Request("active", [7, 8], SamplingParams(max_tokens=8), None)
        active.status = RequestStatus.RUNNING
        active.num_computed_tokens = 1
        active.is_prefill_chunk = initial == "prefill"
        if initial == "skipped":
            active.next_decode_eligible_step = 8
        sched.running.append(active)
        sched.requests["active"] = active
    for index, count in enumerate(prompts):
        rid = f"wait-{index}"
        req = Request(rid, [7] * count, SamplingParams(max_tokens=8), None)
        if remote:
            req.kv_transfer_params = dict(do_remote_prefill=True, do_remote_decode=False,
                                          remote_engine_id="p", remote_bootstrap_addr="http://p",
                                          transfer_id=rid)
        sched.connector.on_new_request(req)
        sched.requests[rid] = req
        sched.waiting.add_request(req)
    output = sched.schedule()
    if initial == "decode":
        assert output.num_scheduled_tokens == {"active": 1}
        assert not output.kv_connector_metadata.reqs_to_recv
        sched.running.clear()
        output = sched.schedule()
    assert not output.scheduled_spec_decode_tokens
    assert [item.req_id for item in output.scheduled_new_reqs] == [
        f"wait-{index}" for index in range(len(prompts))
    ]
    assert [output.num_scheduled_tokens[f"wait-{i}"] for i in range(len(prompts))] == list(prompts)
    assert not sched.connector.connector_scheduler._transfer_owners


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
