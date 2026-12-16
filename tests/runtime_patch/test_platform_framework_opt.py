# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests.fixtures.vllm_source import resolve_target_vllm_root

# Unit tests activate adapters explicitly and therefore disable plugin discovery.
os.environ.setdefault("VLLM_PLUGINS", "__disabled__")

from vllm_hcu.patch.platform.framework_opt import (
    patch_engine_core,
    patch_kv_connector_factory,
    patch_mooncake_connector,
    patch_multiproc_executor,
    patch_output_processor,
    patch_outputs,
    patch_parallel_state,
    patch_scheduler,
)


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def test_clean_vllm_real_factory_and_runtime_contract_smoke():
    # Run before this process imports the heavy Mooncake/model stack so the
    # independent clean-vLLM smoke does not temporarily double memory use.
    _run_clean_vllm_real_factory_and_runtime_contract_smoke()


def test_clean_vllm_smoke_prefers_explicit_source_root(
    tmp_path, monkeypatch
):
    target_root = tmp_path / "target-vllm"
    target_package = target_root / "vllm"
    target_package.mkdir(parents=True)
    (target_package / "__init__.py").touch()
    monkeypatch.setenv("VLLM_SOURCE_ROOT", str(target_root))

    def fail_if_installed_vllm_is_discovered(_name):
        raise AssertionError(
            "installed vLLM discovery must not run when VLLM_SOURCE_ROOT is set"
        )

    monkeypatch.setattr(
        importlib.util, "find_spec", fail_if_installed_vllm_is_discovered
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout="platform-framework-real-smoke-ok\n",
            stderr="",
        ),
    )

    _run_clean_vllm_real_factory_and_runtime_contract_smoke()


def test_group_coordinator_all_to_all_delegates_to_device_communicator():
    calls = []

    class GroupCoordinator:
        def reduce_scatter(self, input_, dim=-1):
            return input_

    class Communicator:
        def all_to_all_single(self, output, input):
            calls.append((output, input))
            return "done"

    module = _module(patch_parallel_state.TARGET_MODULE, GroupCoordinator=GroupCoordinator)
    assert patch_parallel_state.apply_to_module(module) is True
    group = GroupCoordinator()
    group.device_communicator = Communicator()
    assert group.all_to_all_single("out", "in") == "done"
    assert calls == [("out", "in")]
    assert patch_parallel_state.apply_to_module(module) is False


def _fake_factory_module():
    class KVConnectorFactory:
        _registry = {}

        @classmethod
        def get_connector_class(cls, config):
            return config.connector_cls

        @classmethod
        def create_connector(cls, config, role, kv_cache_config):
            return config.connector_cls(config, role, kv_cache_config)

    return _module(
        patch_kv_connector_factory.TARGET_MODULE,
        KVConnectorFactory=KVConnectorFactory,
        supports_hma=lambda connector: True,
    )


def test_kv_factory_registers_hcu_connectors_lazily(monkeypatch):
    imports = []

    class MooncakeConnector:
        pass

    def fake_import(name):
        imports.append(name)
        return SimpleNamespace(MooncakeConnector=MooncakeConnector)

    monkeypatch.setattr(patch_kv_connector_factory.importlib, "import_module", fake_import)
    module = _fake_factory_module()
    factory = module.KVConnectorFactory
    assert patch_kv_connector_factory.apply_to_module(module) is True
    assert imports == []
    for name, expected in patch_kv_connector_factory._HCU_CONNECTORS.items():
        loader = factory._registry[name]
        assert loader._hcu_connector_target == expected
    assert factory._registry["MooncakeConnector"]() is MooncakeConnector
    assert imports == [patch_kv_connector_factory._HCU_CONNECTORS["MooncakeConnector"][0]]
    assert patch_kv_connector_factory.apply_to_module(module) is False


def test_kv_factory_dp_rank_is_optional_and_compatible(monkeypatch):
    module = _fake_factory_module()
    patch_kv_connector_factory.apply_to_module(module)

    class Connector:
        def __init__(self, config, role, kv_cache_config):
            self.args = (config, role, kv_cache_config)

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(connector_cls=Connector),
        connector_cls=Connector,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        parallel_config=SimpleNamespace(data_parallel_rank=7),
    )
    monkeypatch.setattr(patch_kv_connector_factory.henvs, "VLLM_HCU_USE_DP_CONNECTOR", False)
    assert "dp_rank" in inspect.signature(
        module.KVConnectorFactory.create_connector
    ).parameters
    result = module.KVConnectorFactory.create_connector(config, "role", "cache")
    assert isinstance(result, Connector)


def test_kv_factory_passes_dp_rank_only_to_supporting_connector(monkeypatch):
    module = _fake_factory_module()
    patch_kv_connector_factory.apply_to_module(module)

    class Connector:
        def __init__(self, config, role, kv_cache_config, dp_rank=-1):
            self.dp_rank = dp_rank

    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(connector_cls=Connector),
        connector_cls=Connector,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        parallel_config=SimpleNamespace(data_parallel_rank=7),
    )
    monkeypatch.setattr(patch_kv_connector_factory.henvs, "VLLM_HCU_USE_DP_CONNECTOR", True)
    result = module.KVConnectorFactory.create_connector(config, "role", "cache")
    assert result.dp_rank == 7


def _fake_scheduler_module():
    class MambaSpec:
        pass

    class Scheduler:
        observed_eagle_groups = None

        def __init__(
            self,
            vllm_config,
            kv_cache_config,
            structured_output_manager,
            block_size,
            hash_block_size=None,
            mm_registry=None,
            include_finished_set=False,
            log_stats=False,
        ):
            type(self).observed_eagle_groups = [
                group.is_eagle_group for group in kv_cache_config.kv_cache_groups
            ]
            self.block_size = block_size
            self.cache_config = SimpleNamespace(block_size=64)

        def schedule(self, throttle_prefills=False):
            return "official"

        def update_draft_token_ids(self, draft_token_ids):
            return None

        def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
            return None

        def _update_after_schedule(self, scheduler_output):
            return None

        def _mamba_block_aligned_split(self, request, num_new_tokens, *args, **kwargs):
            return None

    for name in (
        "_select_waiting_queue_for_scheduling",
        "_is_blocked_waiting_status",
        "_try_promote_blocked_waiting_request",
        "_try_schedule_encoder_inputs",
        "_build_kv_connector_meta",
        "_inflight_prefill_reserved_blocks",
        "_make_cached_request_data",
        "_preempt_request",
    ):
        setattr(Scheduler, name, lambda self, *args, **kwargs: None)
    return _module(
        patch_scheduler.TARGET_MODULE,
        Scheduler=Scheduler,
        MambaSpec=MambaSpec,
    )



def test_multi_mtp_uses_existing_draft_token_ids_channel():
    module = _fake_scheduler_module()
    assert patch_scheduler.apply_to_module(module) is True
    assert callable(module.Scheduler.update_draft_token_ids)
    assert callable(module.Scheduler.update_draft_token_ids_in_output)


def test_pp_spec_decode_is_delayed_by_pipeline_depth():
    module = _fake_scheduler_module()
    assert patch_scheduler.apply_to_module(module) is True
    request = SimpleNamespace(
        is_prefill_chunk=False,
        next_decode_eligible_step=0,
    )
    scheduler = object.__new__(module.Scheduler)
    scheduler.use_v2_model_runner = True
    scheduler.use_pp = True
    scheduler.vllm_config = SimpleNamespace(speculative_config=object())
    scheduler.current_step = 11
    scheduler.parallel_config = SimpleNamespace(pipeline_parallel_size=8)
    scheduler.requests = {"req": request}

    scheduler._update_after_schedule(
        SimpleNamespace(num_scheduled_tokens={"req": 1})
    )

    assert request.next_decode_eligible_step == 19


@pytest.mark.parametrize(
    ("use_pp", "speculative_config", "is_prefill_chunk"),
    [(False, object(), False), (True, None, False), (True, object(), True)],
)
def test_pp_spec_decode_cadence_does_not_change_other_paths(
    use_pp: bool,
    speculative_config: object | None,
    is_prefill_chunk: bool,
):
    module = _fake_scheduler_module()
    assert patch_scheduler.apply_to_module(module) is True
    request = SimpleNamespace(
        is_prefill_chunk=is_prefill_chunk,
        next_decode_eligible_step=7,
    )
    scheduler = object.__new__(module.Scheduler)
    scheduler.use_v2_model_runner = True
    scheduler.use_pp = use_pp
    scheduler.vllm_config = SimpleNamespace(
        speculative_config=speculative_config
    )
    scheduler.current_step = 11
    scheduler.parallel_config = SimpleNamespace(pipeline_parallel_size=8)
    scheduler.requests = {"req": request}

    scheduler._update_after_schedule(
        SimpleNamespace(num_scheduled_tokens={"req": 1})
    )

    assert request.next_decode_eligible_step == 7


def test_scheduler_connects_step5_admission_after_core_init():
    module = _fake_scheduler_module()
    bound = []
    module.Scheduler.connector = SimpleNamespace(
        _bind_step5_kv_admission=lambda scheduler: bound.append((scheduler, scheduler.block_size))
    )
    assert patch_scheduler.apply_to_module(module) is True
    scheduler = module.Scheduler(
        SimpleNamespace(), SimpleNamespace(kv_cache_groups=[]),
        structured_output_manager=None, block_size=64,
    )
    assert bound == [(scheduler, 64)]


def test_qwen4_exp_mtp_group_is_not_modified_at_scheduler_boundary():
    module = _fake_scheduler_module()
    assert patch_scheduler.apply_to_module(module) is True
    groups = [
        SimpleNamespace(
            layer_names=["model.layers.0.linear_attn"],
            is_eagle_group=False,
        ),
        SimpleNamespace(
            layer_names=["mtp.layers.48.self_attn"],
            is_eagle_group=False,
        ),
    ]
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen4_exp"),
        ),
        speculative_config=SimpleNamespace(use_eagle_block_drop=lambda: True),
    )
    module.Scheduler(
        vllm_config,
        SimpleNamespace(kv_cache_groups=groups),
        structured_output_manager=None,
        block_size=16,
    )
    assert module.Scheduler.observed_eagle_groups == [False, False]
    assert [group.is_eagle_group for group in groups] == [False, False]



def _fake_engine_core_module(calls):
    class EngineCore:
        def post_step(self, model_executed):
            calls.append(("post", model_executed))
            if not self.async_scheduling and self.use_spec_decode and model_executed:
                draft_token_ids = self.model_executor.take_draft_token_ids()
                if draft_token_ids is not None:
                    self.scheduler.update_draft_token_ids(draft_token_ids)
            return "official"

    class EngineCoreProc:
        def __init__(self, vllm_config=None):
            pass

        def _handle_client_request(self, request_type, request):
            calls.append(("handle", request_type, request))
            return "handled"

    return _module(
        patch_engine_core.TARGET_MODULE,
        EngineCore=EngineCore,
        EngineCoreProc=EngineCoreProc,
        EngineCoreRequestType=SimpleNamespace(ADD="add"),
    )


def test_engine_core_registers_dp_connector_request(monkeypatch):
    calls = []
    module = _fake_engine_core_module(calls)
    patch_engine_core.apply_to_module(module)
    monkeypatch.setattr(patch_engine_core, "_prepare_engine_core_runtime", lambda: None)
    monkeypatch.setattr(patch_engine_core, "_set_engine_core_process_role", lambda: None)
    connector = SimpleNamespace(
        register_req=lambda request_id: calls.append(("register", request_id))
    )
    proc = module.EngineCoreProc()
    proc.scheduler = SimpleNamespace(connector=connector)
    monkeypatch.setattr(patch_engine_core.henvs, "VLLM_HCU_USE_DP_CONNECTOR", True)
    request = (SimpleNamespace(request_id="r1"), 0)
    assert proc._handle_client_request("add", request) == "handled"
    assert calls[0] == ("register", "r1")


def test_engine_core_dp_connector_rejects_malformed_add_requests(monkeypatch):
    calls = []
    module = _fake_engine_core_module(calls)
    patch_engine_core.apply_to_module(module)
    monkeypatch.setattr(patch_engine_core, "_prepare_engine_core_runtime", lambda: None)
    monkeypatch.setattr(patch_engine_core, "_set_engine_core_process_role", lambda: None)
    monkeypatch.setattr(patch_engine_core.henvs, "VLLM_HCU_USE_DP_CONNECTOR", True)
    proc = module.EngineCoreProc()
    proc.scheduler = SimpleNamespace(
        connector=SimpleNamespace(register_req=lambda request_id: None)
    )

    for request in (None, (), [], SimpleNamespace(request_id="r1")):
        with pytest.raises(RuntimeError, match="non-empty tuple"):
            proc._handle_client_request("add", request)
    with pytest.raises(RuntimeError, match="missing request_id"):
        proc._handle_client_request("add", (object(), 0))

    proc.scheduler = SimpleNamespace(connector=None)
    with pytest.raises(RuntimeError, match="has no connector"):
        proc._handle_client_request("add", (SimpleNamespace(request_id="r1"), 0))
    proc.scheduler = SimpleNamespace(connector=object())
    with pytest.raises(RuntimeError, match="required register_req"):
        proc._handle_client_request("add", (SimpleNamespace(request_id="r1"), 0))
    assert calls == []


def test_engine_core_dp_connector_feature_off_delegates_malformed_request(
    monkeypatch,
):
    calls = []
    module = _fake_engine_core_module(calls)
    patch_engine_core.apply_to_module(module)
    monkeypatch.setattr(patch_engine_core, "_prepare_engine_core_runtime", lambda: None)
    monkeypatch.setattr(patch_engine_core, "_set_engine_core_process_role", lambda: None)
    monkeypatch.setattr(patch_engine_core.henvs, "VLLM_HCU_USE_DP_CONNECTOR", False)
    proc = module.EngineCoreProc()

    assert proc._handle_client_request("add", None) == "handled"
    assert calls == [("handle", "add", None)]


def test_engine_core_preloads_hcu_worker_before_worker_patches(monkeypatch):
    events = []
    monkeypatch.setattr(
        patch_engine_core, "_set_engine_core_process_role", lambda: events.append("role")
    )
    monkeypatch.setattr(
        patch_engine_core.importlib,
        "import_module",
        lambda name: events.append(("import", name)),
    )
    from vllm_hcu.patch import worker as worker_dispatcher

    monkeypatch.setattr(
        worker_dispatcher,
        "prepare_worker_patches",
        lambda: events.append("prepare"),
    )

    patch_engine_core._prepare_engine_core_runtime()

    assert events == ["role", ("import", "vllm_hcu.v1.worker"), "prepare"]


def test_engine_core_worker_import_failure_propagates_before_patch_prepare(
    monkeypatch,
):
    events = []
    monkeypatch.setattr(
        patch_engine_core, "_set_engine_core_process_role", lambda: events.append("role")
    )

    def fail_import(name):
        events.append(("import", name))
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(patch_engine_core.importlib, "import_module", fail_import)
    from vllm_hcu.patch import worker as worker_dispatcher

    monkeypatch.setattr(
        worker_dispatcher,
        "prepare_worker_patches",
        lambda: events.append("prepare"),
    )

    with pytest.raises(ModuleNotFoundError, match="vllm_hcu.v1.worker"):
        patch_engine_core._prepare_engine_core_runtime()
    assert events == ["role", ("import", "vllm_hcu.v1.worker")]


def test_engine_core_init_failure_reasserts_process_role(monkeypatch):
    calls = []
    module = _fake_engine_core_module(calls)

    def fail_init(self, vllm_config=None):
        calls.append(("init", vllm_config))
        raise LookupError("engine init failed")

    module.EngineCoreProc.__init__ = fail_init
    patch_engine_core.apply_to_module(module)
    events = []
    monkeypatch.setattr(
        patch_engine_core,
        "_prepare_engine_core_runtime",
        lambda: events.append("prepare"),
    )
    monkeypatch.setattr(
        patch_engine_core,
        "_set_engine_core_process_role",
        lambda: events.append("role"),
    )

    with pytest.raises(LookupError, match="engine init failed"):
        module.EngineCoreProc(vllm_config="config")
    assert calls == [("init", "config")]
    assert events == ["prepare", "role"]


def test_engine_core_preserves_draft_token_channel_for_pp_multi_mtp():
    from vllm.v1.outputs import DraftTokenIds

    calls = []
    module = _fake_engine_core_module(calls)
    official_post_step = module.EngineCore.post_step
    patch_engine_core.apply_to_module(module)
    assert module.EngineCore.post_step is official_post_step

    draft = DraftTokenIds(req_ids=["r1"], draft_token_ids=[[11, 12]])

    def take_draft_token_ids():
        calls.append(("take",))
        return draft

    def update_draft_token_ids(value):
        calls.append(("update", value))

    core = module.EngineCore()
    core.vllm_config = SimpleNamespace(
        additional_config={"hcu": {"enable_multi_layers_mtp": True}},
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    core.async_scheduling = False
    core.use_spec_decode = True
    core.model_executor = SimpleNamespace(
        take_draft_token_ids=take_draft_token_ids,
    )
    core.scheduler = SimpleNamespace(
        update_draft_token_ids=update_draft_token_ids,
    )
    assert core.post_step(True) == "official"
    assert calls == [
        ("post", True),
        ("take",),
        ("update", draft),
    ]


def _fake_output_processor_module(calls):
    class OutputProcessor:
        def process_outputs(
            self,
            engine_core_outputs,
            engine_core_timestamp=None,
            iteration_stats=None,
        ):
            calls.append("official")
            for output in engine_core_outputs:
                self.request_states[output.request_id].is_prefilling = False
            return "result"

    return _module(patch_output_processor.TARGET_MODULE, OutputProcessor=OutputProcessor)


def test_output_processor_mooncake_import_is_feature_lazy(monkeypatch):
    calls = []
    module = _fake_output_processor_module(calls)
    patch_output_processor.apply_to_module(module)
    processor = module.OutputProcessor()
    processor.request_states = {"r": SimpleNamespace(is_prefilling=True)}
    output = SimpleNamespace(request_id="r", kv_transfer_params={})
    monkeypatch.setattr(patch_output_processor.henvs, "VLLM_HCU_MOONCAKE_TTFT_TRACE", False)
    assert processor.process_outputs([output]) == "result"
    assert calls == ["official"]


def test_output_processor_logs_first_decoder_token_once(monkeypatch):
    calls = []
    module = _fake_output_processor_module(calls)
    patch_output_processor.apply_to_module(module)
    processor = module.OutputProcessor()
    processor.request_states = {"r": SimpleNamespace(is_prefilling=True)}
    output = SimpleNamespace(request_id="r", kv_transfer_params={"transfer_id": "x"})
    trace_module = _module(
        patch_mooncake_connector.TARGET_MODULE,
        log_ttft_event=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setitem(sys.modules, trace_module.__name__, trace_module)
    monkeypatch.setattr(patch_output_processor.henvs, "VLLM_HCU_MOONCAKE_TTFT_TRACE", True)
    processor.process_outputs([output])
    processor.process_outputs([output])
    trace_calls = [call for call in calls if isinstance(call, tuple)]
    assert len(trace_calls) == 1
    assert trace_calls[0][0] == ("d_first_token",)


def test_hcu_multiproc_executor_sizes_message_queue_from_v0251_config(monkeypatch):
    from vllm_hcu.v1.executor import multiproc_executor as hcu_executor

    records = []

    class FakeMessageQueue:
        def __init__(self, *args, max_chunks=10, **kwargs):
            records.append(max_chunks)

        @classmethod
        def create_from_handle(cls, handle, rank):
            records.append(("handle", handle, rank))
            return cls(1, 1)

    def fake_parent_init(self):
        hcu_executor._upstream.MessageQueue(4, 4, max_chunk_bytes=1)
        hcu_executor._upstream.MessageQueue(
            4, 4, max_chunk_bytes=1, max_chunks=8
        )
        hcu_executor._upstream.MessageQueue(
            4, 4, max_chunk_bytes=1, max_chunks=20
        )
        with pytest.raises(TypeError, match="max_chunks must be an integer"):
            hcu_executor._upstream.MessageQueue(
                4, 4, max_chunk_bytes=1, max_chunks=None
            )
        hcu_executor._upstream.MessageQueue(1, 1)
        hcu_executor._upstream.MessageQueue.create_from_handle("response", 0)

    monkeypatch.setattr(hcu_executor._upstream, "MessageQueue", FakeMessageQueue)
    monkeypatch.setattr(
        hcu_executor._upstream,
        "current_platform",
        SimpleNamespace(
            update_block_size_for_backend=lambda config: records.append(
                ("block_size", config)
            )
        ),
    )
    monkeypatch.setattr(
        hcu_executor._upstream.MultiprocExecutor,
        "_init_executor",
        fake_parent_init,
    )
    executor = object.__new__(hcu_executor.HcuMultiprocExecutor)
    executor.vllm_config = SimpleNamespace(
        max_concurrent_batches=3,
        cache_config=SimpleNamespace(),
    )
    executor._init_executor()
    assert records == [
        ("block_size", executor.vllm_config),
        12,
        12,
        20,
        10,
        ("handle", "response", 0),
        10,
    ]
    assert hcu_executor._upstream.MessageQueue is FakeMessageQueue
    monkeypatch.setattr(patch_multiproc_executor, "apply", lambda module=None: True)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(distributed_executor_backend="mp")
    )
    assert patch_multiproc_executor.select_hcu_multiproc_executor(config) is True
    assert config.parallel_config.distributed_executor_backend == (
        patch_multiproc_executor.HCU_MULTIPROC_EXECUTOR_PATH
    )
    assert patch_multiproc_executor.select_hcu_multiproc_executor(config) is False


def test_hcu_multiproc_executor_restores_queue_after_parent_failure(monkeypatch):
    from vllm_hcu.v1.executor import multiproc_executor as hcu_executor

    class FakeMessageQueue:
        pass

    def fake_parent_init(self):
        raise LookupError("parent init failed")

    monkeypatch.setattr(hcu_executor._upstream, "MessageQueue", FakeMessageQueue)
    monkeypatch.setattr(
        hcu_executor._upstream.MultiprocExecutor,
        "_init_executor",
        fake_parent_init,
    )
    executor = object.__new__(hcu_executor.HcuMultiprocExecutor)
    executor.vllm_config = SimpleNamespace(max_concurrent_batches=3)

    with pytest.raises(LookupError, match="parent init failed"):
        executor._init_executor()
    assert hcu_executor._upstream.MessageQueue is FakeMessageQueue
    assert hcu_executor._FORK_ORIGINAL_MESSAGE_QUEUE is None
    assert hcu_executor._FORK_PROXY_MESSAGE_QUEUE is None


def test_hcu_multiproc_executor_detects_concurrent_queue_replacement(monkeypatch):
    from vllm_hcu.v1.executor import multiproc_executor as hcu_executor

    class FakeMessageQueue:
        pass

    class ThirdPartyMessageQueue:
        pass

    def fake_parent_init(self):
        hcu_executor._upstream.MessageQueue = ThirdPartyMessageQueue

    monkeypatch.setattr(hcu_executor._upstream, "MessageQueue", FakeMessageQueue)
    monkeypatch.setattr(
        hcu_executor._upstream.MultiprocExecutor,
        "_init_executor",
        fake_parent_init,
    )
    executor = object.__new__(hcu_executor.HcuMultiprocExecutor)
    executor.vllm_config = SimpleNamespace(max_concurrent_batches=3)

    with pytest.raises(RuntimeError, match="replaced concurrently"):
        executor._init_executor()
    assert hcu_executor._upstream.MessageQueue is ThirdPartyMessageQueue
    assert hcu_executor._FORK_ORIGINAL_MESSAGE_QUEUE is None
    assert hcu_executor._FORK_PROXY_MESSAGE_QUEUE is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is POSIX-only")
def test_hcu_multiproc_executor_restores_message_queue_in_fork_child(monkeypatch):
    from vllm_hcu.v1.executor import multiproc_executor as hcu_executor

    class FakeMessageQueue:
        def __init__(self, *args, **kwargs):
            pass

    child_result: list[bytes] = []

    def fake_parent_init(self):
        assert hcu_executor._upstream.MessageQueue is not FakeMessageQueue
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:  # pragma: no cover - assertions are reported by the parent
            try:
                restored = hcu_executor._upstream.MessageQueue is FakeMessageQueue
                os.write(write_fd, b"restored" if restored else b"leaked")
            finally:
                os._exit(0)
        os.close(write_fd)
        child_result.append(os.read(read_fd, 32))
        os.close(read_fd)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0

    monkeypatch.setattr(hcu_executor._upstream, "MessageQueue", FakeMessageQueue)
    monkeypatch.setattr(
        hcu_executor._upstream.MultiprocExecutor,
        "_init_executor",
        fake_parent_init,
    )
    executor = object.__new__(hcu_executor.HcuMultiprocExecutor)
    executor.vllm_config = SimpleNamespace(max_concurrent_batches=3)
    executor._init_executor()

    assert child_result == [b"restored"]
    assert hcu_executor._upstream.MessageQueue is FakeMessageQueue


def test_outputs_keep_model_runner_ipc_stable_and_use_draft_channel():
    @dataclass
    class ModelRunnerOutput:
        req_ids: list[str]
        req_id_to_index: dict[str, int]

    @dataclass
    class DraftTokenIds:
        req_ids: list[str]
        draft_token_ids: list[list[int]]

    module = _module(
        patch_outputs.TARGET_MODULE,
        ModelRunnerOutput=ModelRunnerOutput,
        DraftTokenIds=DraftTokenIds,
        EMPTY_MODEL_RUNNER_OUTPUT=ModelRunnerOutput([], {}),
    )
    assert patch_outputs.apply_to_module(module) is True
    assert not hasattr(ModelRunnerOutput([], {}), "spec_token_ids")
    assert DraftTokenIds(["r"], [[1]]).draft_token_ids == [[1]]
    assert patch_outputs.apply_to_module(module) is False



def _run_clean_vllm_real_factory_and_runtime_contract_smoke():
    repo = Path(__file__).resolve().parents[2]
    clean_vllm = resolve_target_vllm_root()
    script = """
from pathlib import Path
from packaging.version import Version
import os
import vllm
from vllm_hcu.version import __vllm_target_version__
target_root = Path(os.environ['VLLM_SOURCE_ROOT']).resolve()
assert Path(vllm.__file__).resolve().is_relative_to(target_root)
assert Version(vllm.__version__).release[:3] == (0, 28, 1)
assert Version(__vllm_target_version__).release[:3] == (0, 28, 1)
assert 'VLLM_V0251_SOURCE_ROOT' not in os.environ
from vllm_hcu.patch.platform.framework_opt import (
    patch_kv_connector_factory, patch_outputs,
)
for adapter in (
    patch_kv_connector_factory, patch_outputs,
):
    assert adapter.apply() is True
    assert adapter.apply() is False
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
assert getattr(KVConnectorFactory._registry['MooncakeConnector'], '_hcu_connector_target') == (
    'vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector',
    'MooncakeConnector',
)
print('platform-framework-real-smoke-ok')
"""
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "__disabled__"
    env.pop("VLLM_V0251_SOURCE_ROOT", None)
    env["VLLM_SOURCE_ROOT"] = str(clean_vllm)
    env["PYTHONPATH"] = os.pathsep.join((str(repo), str(clean_vllm)))
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "platform-framework-real-smoke-ok" in result.stdout
