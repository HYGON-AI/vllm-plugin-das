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


def _protocol_worker(rank, world_size, init_path, output_dir):
    from vllm.distributed.utils import init_gloo_process_group

    # EngineCore uses a stateless group, without a default global process group.
    store = dist.FileStore(init_path, world_size)
    group = init_gloo_process_group(store, rank, world_size, timedelta(seconds=120))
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
        _protocol_worker,
        args=(world_size, str(tmp_path / f"rendezvous-{world_size}"), str(tmp_path)),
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
            self.initialized = True

    module = ModuleType(pd.TARGET_MODULE)
    module.DPEngineCoreProc = Core
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_role="kv_consumer"))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)
    installed = Mock()
    monkeypatch.setattr(pd, "install", installed)
    assert pd.apply_to_module(module)
    assert not pd.apply_to_module(module)
    assert Core(config).initialized
    monkeypatch.setenv("VLLM_HCU_PREFILL_DELAYER", "1")
    assert Core(config).initialized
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
    assert installed.call_args.args[0] is engine
    installed.reset_mock()
    # Master kill switch disables it.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    Core(config)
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
