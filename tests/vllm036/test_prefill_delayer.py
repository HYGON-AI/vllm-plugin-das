# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU protocol and integration tests for the DP prefill delayer."""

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


def _run_gloo_worker(rank, worker, world_size, init_path, output_dir):
    from vllm.distributed.utils import init_gloo_process_group

    # EngineCore uses a stateless group, without a default global process group.
    store = dist.FileStore(init_path, world_size)
    group = init_gloo_process_group(store, rank, world_size, timedelta(seconds=120))
    try:
        worker(rank, world_size, group, output_dir)
    finally:
        # This group is not in the global registry. Stop its backend while
        # the store is still alive, including when a protocol assertion fails.
        group.shutdown()


def _protocol_worker(rank, world_size, group, output_dir):
    now = [0.0]
    controller = pd.PrefillDelayer(group, rank, world_size, 100, clock=lambda: now[0])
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


@pytest.mark.parametrize("world_size", [2, 4])
def test_multi_rank_late_arrival_timeout_cancel_and_collective_order(
    tmp_path, world_size
):
    mp.spawn(
        _run_gloo_worker,
        args=(
            _protocol_worker,
            world_size,
            str(tmp_path / f"rendezvous-{world_size}"),
            str(tmp_path),
        ),
        nprocs=world_size,
        join=True,
    )
    rows = [
        json.loads((tmp_path / f"protocol-{rank}.json").read_text())
        for rank in range(world_size)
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
    expected_tokens = [100 + r for r in range(world_size)]
    for rank in range(world_size):
        assert rows[rank][2]["tokens"] == expected_tokens
        assert rows[rank][1]["action"] == "idle"
        assert rows[rank][8]["waited_ms"] == 0
    assert rows[0][5]["action"] == "real"
    for rank in range(1, world_size):
        assert rows[rank][5]["action"] == "dummy"


def _manager():
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager

    manager = object.__new__(KVCacheManager)
    manager.max_model_len = 65536
    manager.watermark_blocks = 0
    manager.reclaim_blocks = None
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
        deferred_step=None,
        _wait_for_new_request=lambda queue: False,
        _wait_for_output=lambda future: future.result(),
        batch_queue=deque(),
    )
    engine.scheduler = SimpleNamespace(
        kv_cache_manager=_manager(),
        requests={"finished": object(), "running": object()},
        has_requests=lambda: False,
        should_schedule=lambda: False,
        schedule=Mock(),
        update_from_output=Mock(return_value={}),
    )
    schedule = engine.scheduler.schedule
    engine.step_fn = MethodType(EngineCore.step_with_batch_queue, engine)
    engine.execute_dummy_batch = Mock()
    dummy = engine.execute_dummy_batch
    engine._has_global_unfinished_reqs = lambda pending: pending
    engine._untimed_iteration_details = lambda output: None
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
    controller.unpaired_requests.update(engine.scheduler.requests)

    def complete():
        assert controller.finalized, "must agree before blocking on old GPU work"
        del engine.scheduler.requests["finished"]
        return object()

    future = SimpleNamespace(result=complete)
    engine.batch_queue.append((future, object(), future))
    assert engine._has_global_unfinished_reqs(False)
    outputs, executed = engine.step_fn()
    assert controller.unpaired_requests == {"running"}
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
        total_num_scheduled_tokens=9000, pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )
    future = Mock()
    engine = SimpleNamespace(
        dp_group=None,
        dp_rank=0,
        dp_size=2,
        batch_queue_size=2,
        batch_queue=deque(),
        deferred_step=None,
        num_executed_steps=0,
        is_mm_encoder_only=False,
        is_pooling_model=False,
    )
    engine.scheduler = SimpleNamespace(
        kv_cache_manager=_manager(),
        has_requests=lambda: True,
        should_schedule=lambda: True,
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


@pytest.mark.parametrize(
    ("dp_size", "backend"),
    [
        (2, "allgather_reducescatter"),
        (4, "deepep_high_throughput"),
    ],
)
def test_adapter_default_off_consumer_ignored_and_supported_producer(
    monkeypatch, dp_size, backend
):
    class Core:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.initialized = True

        def run_busy_loop(self):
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
    config.kv_transfer_config.kv_role = "kv_producer"
    config.parallel_config = SimpleNamespace(
        enable_expert_parallel=True,
        data_parallel_size=dp_size,
        all2all_backend=backend,
        enable_dbo=False,
    )
    config.scheduler_config = SimpleNamespace(prefill_schedule_interval=1)
    config.use_v2_model_runner = True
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
    for unsupported_backend in ("deepep_low_latency", "deepep_auto"):
        config.parallel_config.all2all_backend = unsupported_backend
        with pytest.raises(ValueError, match="all2all backend"):
            Core(config)
    installed.assert_not_called()


def test_real_scheduler_defers_running_chunk_without_preemption(tmp_path):
    import torch
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        ManagerConfig,
    )
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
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
            KVCacheGroup(
                {"layer": AttentionSpec(
                    block_size=16, tokens_per_state=1, num_kv_heads=1,
                    head_size=16, dtype=torch.float16,
                )},
                ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=16,
            )
        ],
    )
    scheduler = Scheduler(config, kv, Mock(), block_size=16, collect_stats=False)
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

    spec.activate(SimpleNamespace(vllm_version="0.36.0", requested_capabilities=frozenset()))
    assert applied == []

    with pytest.raises(ValueError, match="VLLM_HCU_PREFILL_DELAYER=1"):
        spec.activate(
            SimpleNamespace(
                vllm_version="0.36.0",
                requested_capabilities=frozenset({"prefill-delayer"}),
            )
        )

    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")
    spec.activate(
        SimpleNamespace(
            vllm_version="0.36.0",
            requested_capabilities=frozenset({"prefill-delayer"}),
        )
    )
    assert applied == [True]


def _supported_producer_config(backend="allgather_reducescatter"):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=2,
            all2all_backend=backend,
            enable_dbo=False,
        ),
        scheduler_config=SimpleNamespace(prefill_schedule_interval=1),
        use_v2_model_runner=True,
    )


@pytest.mark.parametrize("backend", ["allgather_reducescatter", "deepep_high_throughput"])
def test_fresh_spawn_child_installs_delayer_on_first_engine_core_before_scheduling(
    monkeypatch, backend
):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")

    def make_fresh_module():
        module = ModuleType(pd.TARGET_MODULE)
        events = []

        class FreshDPEngineCoreProc:
            def __init__(self, vllm_config):
                events.append("enter_original_init")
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

    module, events = make_fresh_module()
    engine = module.DPEngineCoreProc(_supported_producer_config(backend))
    assert not hasattr(engine, pd._ATTR)
    installed.assert_not_called()
    assert engine.run_busy_loop() == "loop_done"
    assert installed.call_count == 1
    assert installed.call_args.args[0] is engine
    assert events == [
        "enter_original_init",
        "exit_original_init",
        ("run_busy_loop", True),
    ]
    assert engine.run_busy_loop() == "loop_done"
    assert installed.call_count == 1

    installed.reset_mock()
    module, events = make_fresh_module()
    bad_config = _supported_producer_config(backend)
    bad_config.use_v2_model_runner = False
    bad_engine = module.DPEngineCoreProc(bad_config)
    with pytest.raises(ValueError, match="V2 runner"):
        bad_engine.run_busy_loop()
    assert events == ["enter_original_init", "exit_original_init"]
    installed.assert_not_called()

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


def _paired_running_chunk_worker(rank, world_size, group, output_dir):
    from vllm.v1.request import RequestStatus

    now = [0.0]
    controller = pd.PrefillDelayer(group, rank, world_size, 500, clock=lambda: now[0])
    manager = SimpleNamespace(**{pd._ATTR: controller})

    req_long = _request("WAITING", chunk=False)
    req_long.request_id = "req_long"
    req_long.num_prompt_tokens = 256
    req_short = _request("WAITING", chunk=False)
    req_short.request_id = "req_short"
    req_short.num_prompt_tokens = 64

    admitted_at = []
    timestamps = [0.0, 0.001, 0.250, 0.501, 0.502, 0.503]
    for step_idx, ts in enumerate(timestamps):
        now[0] = ts
        controller.begin()
        scheduled_tokens = 0
        if rank == 0:
            if step_idx == 0:
                assert pd._allow_prefill(manager, req_long, 64) is True
                req_long.status = RequestStatus.RUNNING
                req_long.is_prefill_chunk = True
                scheduled_tokens = 64
                admitted_at.append((ts, controller.event["reason"], list(controller.unpaired_requests)))
            else:
                try:
                    assert pd._allow_prefill(manager, req_long, 64) is True
                    scheduled_tokens = 64
                    admitted_at.append((ts, controller.event["reason"], list(controller.unpaired_requests)))
                except pd._PrefillDeferred:
                    scheduled_tokens = 0
        elif step_idx == 0:
            assert pd._allow_prefill(manager, req_short, 64) is True
            scheduled_tokens = 64
        controller.finalize(scheduled_tokens)
        controller.end()

    with open(f"{output_dir}/running-chunk-{rank}.json", "w") as stream:
        json.dump(
            {
                "admitted_at": admitted_at,
                "timeouts": controller.counts["timeouts"],
            },
            stream,
        )


def test_running_chunk_initial_paired_short_peer_finishes_times_out_only_once(tmp_path):
    mp.spawn(
        _run_gloo_worker,
        args=(
            _paired_running_chunk_worker,
            2,
            str(tmp_path / "rendezvous"),
            str(tmp_path),
        ),
        nprocs=2,
        join=True,
    )
    rank0 = json.loads((tmp_path / "running-chunk-0.json").read_text())
    assert [entry[0] for entry in rank0["admitted_at"]] == [0.0, 0.501, 0.502, 0.503]
    assert rank0["admitted_at"][0] == [0.0, "all_ready", []]
    assert rank0["admitted_at"][1] == [0.501, "timeout", ["req_long"]]
    assert rank0["admitted_at"][2][2] == ["req_long"]
    assert rank0["admitted_at"][3][2] == ["req_long"]
    assert rank0["timeouts"] == 1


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
    controller.event = {"reason": "all_ready"}
    assert pd._allow_prefill(manager, req, 64) is True
    assert "request" in controller.unpaired_requests
    controller.negotiate.return_value = False
    controller.event = {"reason": "wait"}
    assert pd._allow_prefill(manager, req, 64) is True


def _real_core_spawn_worker(mode, backend, out_path):
    import os
    from pathlib import Path
    from vllm.v1.engine import core
    from vllm.v1.core.sched.scheduler import Scheduler

    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    os.environ["VLLM_HCU_PREFILL_DELAYER"] = "1"

    assert not getattr(core.DPEngineCoreProc.__init__, pd._WRAPPER, False)
    assert not getattr(core.DPEngineCoreProc.run_busy_loop, pd._WRAPPER, False)

    cfg = _supported_producer_config(backend)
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


@pytest.mark.parametrize(
    ("mode", "backend"),
    [
        ("supported", "allgather_reducescatter"),
        ("supported", "deepep_high_throughput"),
        ("unsupported", "deepep_high_throughput"),
        ("consumer", "allgather_reducescatter"),
    ],
)
def test_real_vllm_dp_engine_core_spawn_first_instance(tmp_path, mode, backend):
    ctx = mp.get_context("spawn")
    out = tmp_path / f"real-core-{mode}-{backend}.json"
    proc = ctx.Process(target=_real_core_spawn_worker, args=(mode, backend, str(out)))
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        pytest.fail(f"spawn child timed out after 120s for mode={mode}, backend={backend}")
    assert proc.exitcode == 0, f"spawn child failed for mode={mode}, backend={backend}"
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
