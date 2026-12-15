# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU protocol and integration tests for v0.33 DP prefill delayer."""

from collections import deque
from contextlib import nullcontext
from datetime import timedelta
import json
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from hcu_vllm_das import prefill_delayer as pd
from hcu_vllm_das import prefill_dp_activation as activation


def _protocol_worker(rank, init_path, output_dir):
    from vllm.distributed.utils import init_gloo_process_group

    # EngineCore uses a stateless group, without a default global process group.
    store = dist.FileStore(init_path, 2)
    group = init_gloo_process_group(store, rank, 2, timedelta(seconds=120))
    now = [0.0]
    controller = pd.PrefillDelayer(group, rank, 2, 100, clock=lambda: now[0])
    results = []
    # Late peer, all idle, timeout with a real/dummy pair, then cancellation.
    cases = [
        (0.0, rank == 0, 0),
        (0.04, rank == 0, 0),
        (0.06, True, 100 + rank),
        (0.07, False, 0),
        (0.08, rank == 0, 0),
        (0.19, rank == 0, 10 if rank == 0 else 0),
        (0.20, rank == 0, 0),
        (0.21, False, 0),
        (0.30, rank == 0, 0),
    ]
    for seconds, ready, tokens in cases:
        now[0] = seconds
        controller.begin()
        allowed = controller.negotiate(ready)
        # Only one readiness collective even for multiple admissions/chunks.
        assert controller.negotiate(ready) == allowed
        controller.finalize(tokens)
        results.append(dict(controller.event))
        controller.end()
    with open(f"{output_dir}/protocol-{rank}.json", "w") as stream:
        json.dump(results, stream)


def test_two_rank_late_arrival_timeout_cancel_and_collective_order(tmp_path):
    mp.spawn(
        _protocol_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    rows = [
        json.loads((tmp_path / f"protocol-{rank}.json").read_text())
        for rank in range(2)
    ]
    assert [row["reason"] for row in rows[0]] == [
        "wait",
        "wait",
        "all_ready",
        "none_ready",
        "wait",
        "timeout",
        "wait",
        "none_ready",
        "wait",
    ]
    assert rows[0][2]["tokens"] == rows[1][2]["tokens"] == [100, 101]
    assert rows[0][5]["action"] == "real"
    assert rows[1][5]["action"] == "dummy"
    assert rows[0][1]["action"] == rows[1][1]["action"] == "idle"
    assert rows[0][8]["waited_ms"] == rows[1][8]["waited_ms"] == 0


def _manager():
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager

    manager = object.__new__(KVCacheManager)
    manager.max_model_len = 65536
    manager.watermark_blocks = 0
    manager.enable_caching = False
    manager.empty_kv_cache_blocks = KVCacheBlocks(([],))
    manager.block_pool = Mock()
    manager.block_pool.get_num_free_blocks.return_value = 100
    manager.coordinator = Mock()
    manager.coordinator.get_num_blocks_to_allocate.return_value = 2
    manager.coordinator.allocate_new_blocks.return_value = ([],)
    return manager


def _request(status="WAITING", chunk=False):
    from vllm.v1.request import RequestStatus

    return SimpleNamespace(
        status=getattr(RequestStatus, status),
        is_prefill_chunk=chunk,
        request_id="request",
        num_computed_tokens=0,
        num_in_flight_tokens=0,
        num_prompt_tokens=60000,
        num_tokens=60000,
    )


@pytest.mark.parametrize("status", ["WAITING", "PREEMPTED"])
def test_native_kv_admission_wait_does_not_allocate_or_advance(status):
    manager = _manager()
    controller = SimpleNamespace(active=True, negotiate=Mock(return_value=False))
    setattr(manager, pd._ATTR, controller)
    allocate = pd._compile_bound(
        manager.allocate_slots,
        pd._guard_allocation,
        {"_hcu_allow_prefill": pd._allow_prefill},
    )
    request = _request(status)
    assert allocate(request, 9000) is None
    controller.negotiate.assert_called_once_with(True)
    manager.coordinator.allocate_new_computed_blocks.assert_not_called()
    manager.coordinator.allocate_new_blocks.assert_not_called()
    assert request.status.name == status and request.num_computed_tokens == 0
    # Native capacity rejection must happen before the readiness vote.
    controller.negotiate.reset_mock()
    manager.block_pool.get_num_free_blocks.return_value = 0
    assert allocate(request, 9000) is None
    controller.negotiate.assert_not_called()


def test_running_chunk_defers_but_timeout_admitted_prompt_keeps_progressing():
    manager = _manager()
    controller = SimpleNamespace(
        active=True, negotiate=Mock(return_value=False), unpaired_requests=set()
    )
    setattr(manager, pd._ATTR, controller)
    with pytest.raises(pd._PrefillDeferred):
        pd._allow_prefill(manager, _request("RUNNING", True), 9000)
    controller.negotiate.assert_called_once_with(True)
    controller.unpaired_requests.add("request")
    assert pd._allow_prefill(manager, _request("RUNNING", True), 9000)
    controller.negotiate.reset_mock()
    assert pd._allow_prefill(manager, _request("RUNNING"), 4)
    assert pd._allow_prefill(manager, _request(), 0)


@pytest.mark.parametrize("peer_tokens", [0, 9000])
def test_native_async_step_agrees_before_old_future_and_keeps_pending_work(
    peer_tokens, monkeypatch
):
    from vllm.v1.engine.core import EngineCore

    engine = SimpleNamespace(
        dp_group=None,
        dp_rank=0,
        dp_size=2,
        batch_queue_size=2,
        batch_queue=deque(),
    )
    engine.scheduler = SimpleNamespace(
        kv_cache_manager=_manager(),
        has_requests=lambda: False,
        schedule=Mock(),
        update_from_output=Mock(return_value={}),
    )
    schedule = engine.scheduler.schedule
    engine.step_fn = MethodType(EngineCore.step_with_batch_queue, engine)
    engine.execute_dummy_batch = Mock()
    dummy = engine.execute_dummy_batch
    engine._has_global_unfinished_reqs = lambda pending: pending
    engine.capture_iteration_details = lambda output: nullcontext()
    engine.log_error_detail = lambda output: nullcontext()
    engine._process_aborts_queue = Mock()
    engine._attach_iteration_details = Mock()
    engine._attach_weight_version = Mock()

    def gather(controller, phase, value, elapsed_us=0):
        return [
            [controller.epoch, phase, value, 0, controller.max_wait_us],
            [
                controller.epoch,
                phase,
                peer_tokens if phase else 0,
                0,
                controller.max_wait_us,
            ],
        ]

    monkeypatch.setattr(pd.PrefillDelayer, "_gather", gather)
    monkeypatch.setattr(pd, "_compile_schedule", lambda original: original)
    pd.install(engine, 100)
    controller = getattr(engine, pd._ATTR)

    def complete():
        assert controller.finalized, "must agree before blocking on old GPU work"
        return object()

    future = SimpleNamespace(result=complete)
    engine.batch_queue.append((future, object(), future))
    assert engine._has_global_unfinished_reqs(False)
    outputs, executed = engine.step_fn()
    assert outputs == {} and not executed
    assert not engine.batch_queue
    engine.execute_dummy_batch()
    assert dummy.call_count == int(peer_tokens > 0)
    schedule.assert_not_called()


@pytest.mark.parametrize("budget", [-1, float("inf"), float("nan")])
def test_invalid_wait_budget_rejected(budget):
    with pytest.raises(ValueError):
        pd.PrefillDelayer(None, 0, 2, budget)


def test_native_async_step_submits_without_draining_previous_work(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    output = SimpleNamespace(
        total_num_scheduled_tokens=9000, pending_structured_output_tokens=False
    )
    future = Mock()
    engine = SimpleNamespace(
        dp_group=None,
        dp_rank=0,
        dp_size=2,
        batch_queue_size=2,
        batch_queue=deque(),
        is_mm_encoder_only=False,
        is_pooling_model=False,
    )
    engine.scheduler = SimpleNamespace(
        kv_cache_manager=_manager(),
        has_requests=lambda: True,
        schedule=Mock(return_value=output),
        get_grammar_bitmask=lambda output: None,
    )
    engine.step_fn = MethodType(EngineCore.step_with_batch_queue, engine)
    engine.log_error_detail = lambda output: nullcontext()
    engine._should_throttle_prefills = lambda: False
    engine.execute_dummy_batch = Mock()
    engine._has_global_unfinished_reqs = lambda pending: pending

    def execute(scheduled, non_block):
        assert getattr(engine, pd._ATTR).finalized
        assert scheduled is output and non_block
        return future

    engine.model_executor = SimpleNamespace(
        execute_model=execute, sample_tokens=Mock(return_value=future)
    )
    monkeypatch.setattr(
        pd.PrefillDelayer,
        "_gather",
        lambda c, phase, value, elapsed_us=0: [
            [c.epoch, phase, value, 0, c.max_wait_us]
        ]
        * 2,
    )
    monkeypatch.setattr(pd, "_compile_schedule", lambda original: original)
    pd.install(engine, 100)
    assert engine.step_fn() == (None, True)
    assert len(engine.batch_queue) == 1
    future.result.assert_not_called()


def _supported_producer_config():
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=2,
            all2all_backend="allgather_reducescatter",
            enable_dbo=False,
        ),
        scheduler_config=SimpleNamespace(prefill_schedule_interval=1),
        use_v2_model_runner=True,
    )


def test_adapter_default_off_consumer_ignored_and_supported_producer(monkeypatch):
    class Core:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.initialized = True
            self.loop_calls = 0

        def run_busy_loop(self):
            self.loop_calls += 1
            return "ran"

    module = ModuleType(pd.TARGET_MODULE)
    module.DPEngineCoreProc = Core
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)

    installed = Mock(side_effect=lambda engine, *_: setattr(engine, pd._ATTR, object()))
    monkeypatch.setattr(pd, "install", installed)
    assert pd.apply_to_module(module)
    assert not pd.apply_to_module(module)
    assert Core(config).initialized
    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")
    consumer_engine = Core(config)
    assert consumer_engine.initialized
    assert consumer_engine.run_busy_loop() == "ran"
    installed.assert_not_called()
    config = _supported_producer_config()
    # Works with VLLM_HCU_USE_CUSTOM_OPS unset (master defaults True).
    engine = Core(config)
    assert installed.call_count == 1
    assert installed.call_args.args[0] is engine
    # Entering run_busy_loop must not reinstall when __init__ already installed.
    assert engine.run_busy_loop() == "ran"
    assert installed.call_count == 1
    installed.reset_mock()
    # Master kill switch disables it.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    off_engine = Core(config)
    assert off_engine.run_busy_loop() == "ran"
    installed.assert_not_called()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    config.use_v2_model_runner = False
    with pytest.raises(ValueError, match="V2 runner"):
        Core(config)
    config.use_v2_model_runner = True
    config.parallel_config.enable_elastic_ep = True
    with pytest.raises(ValueError, match="V2 runner"):
        Core(config)


def test_fresh_spawn_child_installs_delayer_on_first_engine_core_before_scheduling(
    monkeypatch,
):
    """Simulate default spawn child where apply() runs inside EngineCore.__init__."""
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")

    def make_fresh_module():
        module = ModuleType(pd.TARGET_MODULE)
        events = []

        class FreshDPEngineCoreProc:
            def __init__(self, vllm_config):
                events.append("enter_original_init")
                # Mirrors EngineCore.__init__ calling load_general_plugins()
                # after DPEngineCoreProc.__init__ already entered its original frame.
                assert pd.apply_to_module(module) is True
                self.vllm_config = vllm_config
                events.append("exit_original_init")

            def run_busy_loop(self):
                events.append(("run_busy_loop", hasattr(self, pd._ATTR)))
                return "loop_done"

        module.DPEngineCoreProc = FreshDPEngineCoreProc
        return module, events

    installed = Mock(side_effect=lambda engine, *_: setattr(engine, pd._ATTR, object()))
    monkeypatch.setattr(pd, "install", installed)

    # 1. Supported kv_producer: first instance misses __init__ wrapper,
    #    must be installed before run_busy_loop schedules anything.
    module, events = make_fresh_module()
    engine = module.DPEngineCoreProc(_supported_producer_config())
    assert not hasattr(engine, pd._ATTR)
    assert installed.call_count == 0
    assert engine.run_busy_loop() == "loop_done"
    assert installed.call_count == 1
    assert installed.call_args.args[0] is engine
    assert events == [
        "enter_original_init",
        "exit_original_init",
        ("run_busy_loop", True),
    ]
    # Re-entering run_busy_loop is idempotent.
    assert engine.run_busy_loop() == "loop_done"
    assert installed.call_count == 1

    # 2. Unsupported kv_producer on first spawn instance fails before loop runs.
    installed.reset_mock()
    module, events = make_fresh_module()
    bad_config = _supported_producer_config()
    bad_config.use_v2_model_runner = False
    bad_engine = module.DPEngineCoreProc(bad_config)
    with pytest.raises(ValueError, match="V2 runner"):
        bad_engine.run_busy_loop()
    assert events == ["enter_original_init", "exit_original_init"]
    installed.assert_not_called()

    # 3. kv_consumer on first spawn instance is left untouched.
    installed.reset_mock()
    module, events = make_fresh_module()
    consumer_cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_consumer")
    )
    consumer_engine = module.DPEngineCoreProc(consumer_cfg)
    assert consumer_engine.run_busy_loop() == "loop_done"
    assert events == [
        "enter_original_init",
        "exit_original_init",
        ("run_busy_loop", False),
    ]
    installed.assert_not_called()


def test_apply_to_module_requires_run_busy_loop_contract():
    class MissingLoop:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config

    module = ModuleType(pd.TARGET_MODULE)
    module.DPEngineCoreProc = MissingLoop
    with pytest.raises(pd.PrefillDelayerCompatibilityError, match="run_busy_loop"):
        pd.apply_to_module(module)


def _paired_running_chunk_worker(rank, init_path, output_dir):
    from vllm.distributed.utils import init_gloo_process_group

    store = dist.FileStore(init_path, 2)
    group = init_gloo_process_group(store, rank, 2, timedelta(seconds=120))
    now = [0.0]
    controller = pd.PrefillDelayer(group, rank, 2, 500, clock=lambda: now[0])
    manager = SimpleNamespace(**{pd._ATTR: controller})

    # Rank 0: 256-token prompt (4 x 64 chunks); Rank 1: 64-token prompt (1 x 64 chunk).
    req_long = _request("WAITING", chunk=False)
    req_long.request_id = "req_long"
    req_long.num_prompt_tokens = 256
    req_short = _request("WAITING", chunk=False)
    req_short.request_id = "req_short"
    req_short.num_prompt_tokens = 64

    from vllm.v1.request import RequestStatus

    admitted_at = []
    # Timeline of scheduling passes shared by both ranks:
    # t=0.000: both WAITING -> all_ready, chunk 1 runs on both; req_short finishes.
    # t=0.001, 0.250: req_long RUNNING chunk 2 waits for idle rank 1.
    # t=0.501: req_long RUNNING chunk 2 times out (admitted once, added to unpaired_requests).
    # t=0.502: req_long RUNNING chunk 3 admitted immediately (no second 500ms wait).
    # t=0.503: req_long RUNNING chunk 4 admitted immediately (no third 500ms wait).
    timestamps = [0.0, 0.001, 0.250, 0.501, 0.502, 0.503]
    for step_idx, ts in enumerate(timestamps):
        now[0] = ts
        controller.begin()
        scheduled_tokens = 0
        if rank == 0:
            if step_idx == 0:
                allowed = pd._allow_prefill(manager, req_long, 64)
                assert allowed is True
                req_long.status = RequestStatus.RUNNING
                req_long.is_prefill_chunk = True
                scheduled_tokens = 64
                admitted_at.append((ts, controller.event["reason"], list(controller.unpaired_requests)))
            else:
                try:
                    allowed = pd._allow_prefill(manager, req_long, 64)
                    assert allowed is True
                    scheduled_tokens = 64
                    admitted_at.append((ts, controller.event["reason"], list(controller.unpaired_requests)))
                except pd._PrefillDeferred:
                    scheduled_tokens = 0
        else:
            if step_idx == 0:
                allowed = pd._allow_prefill(manager, req_short, 64)
                assert allowed is True
                scheduled_tokens = 64
        controller.finalize(scheduled_tokens)
        controller.end()

    # Simulate request completion cleanup in step_with_delayer finally block.
    controller.unpaired_requests.intersection_update({})
    with open(f"{output_dir}/running-chunk-{rank}.json", "w") as stream:
        json.dump(
            {
                "admitted_at": admitted_at,
                "timeouts": controller.counts["timeouts"],
                "unpaired_after_finish": list(controller.unpaired_requests),
            },
            stream,
        )


def test_running_chunk_initial_paired_short_peer_finishes_times_out_only_once(tmp_path):
    mp.spawn(
        _paired_running_chunk_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    rank0 = json.loads((tmp_path / "running-chunk-0.json").read_text())
    # All 4 chunks admitted: chunk 1 at t=0 (all_ready), chunk 2 at t=0.501 (timeout),
    # chunks 3 & 4 immediately at t=0.502 and t=0.503 without extra 500ms waits.
    assert [entry[0] for entry in rank0["admitted_at"]] == [0.0, 0.501, 0.502, 0.503]
    assert rank0["admitted_at"][0] == [0.0, "all_ready", []]
    assert rank0["admitted_at"][1] == [0.501, "timeout", ["req_long"]]
    assert rank0["admitted_at"][2][2] == ["req_long"]
    assert rank0["admitted_at"][3][2] == ["req_long"]
    assert rank0["timeouts"] == 1
    assert rank0["unpaired_after_finish"] == []


def test_running_chunk_exemption_recorded_on_timeout_and_preserved_across_all_ready():
    manager = _manager()
    controller = SimpleNamespace(
        active=True,
        negotiate=Mock(return_value=True),
        event={"reason": "timeout"},
        unpaired_requests=set(),
    )
    setattr(manager, pd._ATTR, controller)
    req = _request("RUNNING", True)
    assert pd._allow_prefill(manager, req, 64) is True
    assert "request" in controller.unpaired_requests
    # Subsequent paired chunk must not drop the exemption before completion.
    controller.event = {"reason": "all_ready"}
    assert pd._allow_prefill(manager, req, 64) is True
    assert "request" in controller.unpaired_requests
    # Subsequent unpaired chunk bypasses deferral without waiting again.
    controller.negotiate.return_value = False
    controller.event = {"reason": "wait"}
    assert pd._allow_prefill(manager, req, 64) is True


def test_real_scheduler_defers_running_chunk_without_preemption(tmp_path):
    import torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.request import Request, RequestStatus

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                max_position_embeddings=512,
            )
        )
    )
    cache = CacheConfig(block_size=16, enable_prefix_caching=False)
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(model),
            skip_tokenizer_init=True,
            dtype="float16",
            max_model_len=512,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=512,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=8,
            enable_chunked_prefill=True,
            watermark=0.0,
        ),
        cache_config=cache,
    )
    cache.num_gpu_blocks = 64
    kv = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16
                ),
            )
        ],
    )
    register_all_kvcache_specs(config)
    scheduler = Scheduler(config, kv, Mock(), block_size=16, log_stats=False)
    request = Request("chunk", list(range(128)), SamplingParams(max_tokens=2), None)
    request.status = RequestStatus.RUNNING
    manager = scheduler.kv_cache_manager
    manager.allocate_slots(request, 64)
    request.num_computed_tokens = 64
    request.is_prefill_chunk = True
    scheduler.requests[request.request_id] = request
    scheduler.running.append(request)
    before = manager.get_block_ids(request.request_id)
    controller = SimpleNamespace(
        active=True, negotiate=Mock(return_value=False), unpaired_requests=set()
    )
    setattr(manager, pd._ATTR, controller)
    manager.allocate_slots = pd._compile_bound(
        manager.allocate_slots,
        pd._guard_allocation,
        {"_hcu_allow_prefill": pd._allow_prefill},
    )
    scheduler.schedule = pd._compile_schedule(scheduler.schedule)
    output = scheduler.schedule()
    assert output.total_num_scheduled_tokens == 0
    assert not output.preempted_req_ids
    assert request.status == RequestStatus.RUNNING
    assert request.num_computed_tokens == 64 and request.num_preemptions == 0
    assert manager.get_block_ids(request.request_id) == before
    assert scheduler.running == [request]
    controller.negotiate.return_value = True
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"chunk": 64}
    assert request.num_computed_tokens == 128 and request.num_preemptions == 0


def test_extension_activation_gates_prefill_delayer(monkeypatch):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_EP_IDLE", raising=False)

    applied = []
    monkeypatch.setattr(pd, "apply", lambda: applied.append(True))

    spec = activation.extension_spec()
    assert spec.name == "das-hcu-prefill-dp"
    assert "prefill-delayer" in spec.capabilities

    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert applied == []

    with pytest.raises(ValueError, match="VLLM_HCU_PREFILL_DELAYER=1"):
        spec.activate(
            SimpleNamespace(
                vllm_version="0.33.0",
                requested_capabilities=frozenset({"prefill-delayer"}),
            )
        )

    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")
    spec.activate(
        SimpleNamespace(
            vllm_version="0.33.0",
            requested_capabilities=frozenset({"prefill-delayer"}),
        )
    )
    assert applied == [True]


def _real_core_spawn_worker(mode, out_path):
    import os
    from pathlib import Path
    from vllm.v1.engine import core
    from vllm.v1.core.sched.scheduler import Scheduler

    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    os.environ["VLLM_HCU_PREFILL_DELAYER"] = "1"

    assert not getattr(core.DPEngineCoreProc.__init__, pd._WRAPPER, False)
    assert not getattr(core.DPEngineCoreProc.run_busy_loop, pd._WRAPPER, False)

    cfg = _supported_producer_config()
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.dp_sync_interval = 1
    cfg.parallel_config.enable_fault_tolerance = True
    cfg.model_config = SimpleNamespace(is_moe=True)
    if mode == "unsupported":
        cfg.use_v2_model_runner = False
    elif mode == "consumer":
        cfg.kv_transfer_config.kv_role = "kv_consumer"

    loop_saw_installed = []

    def fake_engine_core_proc_init(self, vllm_config, *args, **kwargs):
        self.dp_rank = 0
        self.dp_size = 2
        self.dp_group = None
        # Exact fresh-spawn timing: EngineCore.__init__ activates the plugin
        # AFTER DPEngineCoreProc.__init__ already entered its original frame.
        assert pd.apply() is True
        self.vllm_config = vllm_config
        self.batch_queue = None
        self.enable_fault_tolerance = True
        self.ft_sentinel = Mock()
        sched = object.__new__(Scheduler)
        sched.kv_cache_manager = _manager()
        sched.requests = {}
        sched.has_requests = lambda: False
        self.scheduler = sched
        self.step_fn = MethodType(core.EngineCore.step, self)
        self.execute_dummy_batch = Mock()
        self._has_global_unfinished_reqs = lambda pending: pending
        self.shutdown = Mock()

    core.EngineCoreProc.__init__ = fake_engine_core_proc_init
    core.DPEngineCoreProc._handle_shutdown = lambda self: (
        loop_saw_installed.append(hasattr(self, pd._ATTR)) or False
    )

    engine = core.DPEngineCoreProc(cfg, True, "", None, False)
    installed_after_init = hasattr(engine, pd._ATTR)

    raised = None
    try:
        engine.run_busy_loop()
    except SystemExit:
        pass
    except Exception as exc:
        raised = f"{type(exc).__name__}: {exc}"

    Path(out_path).write_text(
        json.dumps(
            {
                "installed_after_init": installed_after_init,
                "installed_at_loop": hasattr(engine, pd._ATTR),
                "loop_saw_installed": loop_saw_installed,
                "ft_on_fault_calls": engine.ft_sentinel.on_fault.call_count,
                "raised": raised,
            }
        )
    )


@pytest.mark.parametrize("mode", ["supported", "unsupported", "consumer"])
def test_real_vllm_dp_engine_core_spawn_first_instance(tmp_path, mode):
    ctx = mp.get_context("spawn")
    out = tmp_path / f"real-core-{mode}.json"
    proc = ctx.Process(target=_real_core_spawn_worker, args=(mode, str(out)))
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        pytest.fail(f"spawn child timed out after 120s for mode={mode}")
    assert proc.exitcode == 0, f"spawn child failed for mode={mode}"
    res = json.loads(out.read_text())
    assert res["installed_after_init"] is False
    if mode == "supported":
        assert res["installed_at_loop"] is True
        assert res["loop_saw_installed"] == [True]
        assert res["raised"] is None
    elif mode == "unsupported":
        assert res["installed_at_loop"] is False
        assert res["loop_saw_installed"] == []
        assert res["ft_on_fault_calls"] == 0
        assert res["raised"] is not None and "ValueError:" in res["raised"]
    else:
        assert res["installed_at_loop"] is False
        assert res["loop_saw_installed"] == [False]
        assert res["raised"] is None


def test_install_closes_trace_on_shutdown(tmp_path, monkeypatch):
    from vllm.v1.engine.core import EngineCore

    engine = SimpleNamespace(
        dp_group=None,
        dp_rank=0,
        dp_size=2,
        batch_queue=None,
        execute_dummy_batch=Mock(),
        _has_global_unfinished_reqs=lambda pending: pending,
        shutdown=Mock(),
    )
    engine.scheduler = SimpleNamespace(
        kv_cache_manager=_manager(),
        has_requests=lambda: False,
        schedule=Mock(),
    )
    engine.step_fn = MethodType(EngineCore.step, engine)
    monkeypatch.setattr(pd, "_compile_schedule", lambda original: original)

    pd.install(engine, 100, trace_dir=str(tmp_path))
    controller = getattr(engine, pd._ATTR)
    trace_handle = controller.trace
    assert trace_handle is not None and not trace_handle.closed

    engine.shutdown()
    assert trace_handle.closed
    assert controller.trace is None
