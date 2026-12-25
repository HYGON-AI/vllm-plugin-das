# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from packaging.version import Version

from tests.fixtures.vllm_source import resolve_target_vllm_root
import vllm_hcu.patch.worker as worker_dispatcher
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator
from vllm_hcu.patch.runtime_state import LatchedPatchError, PatchRegistry, PatchStatus
from vllm_hcu.version import __vllm_target_version__


REPO = Path(__file__).resolve().parents[2]
TARGET_RELEASE = Version(__vllm_target_version__).release[:3]
TARGET_VLLM_ROOT = resolve_target_vllm_root()
if TARGET_RELEASE != (0, 28, 1):
    raise RuntimeError(
        "worker dispatcher tests require the v0.28.1 target release, got "
        f"{__vllm_target_version__}"
    )

_TARGET_SOURCE_ASSERTION = r'''
import os as _vllm_hcu_os
from pathlib import Path as _VllmHcuPath
from packaging.version import Version as _VllmHcuVersion
import vllm as _vllm_hcu_target
from vllm_hcu.version import __vllm_target_version__ as _vllm_hcu_target_version
_vllm_hcu_root = _VllmHcuPath(
    _vllm_hcu_os.environ["VLLM_SOURCE_ROOT"]
).resolve()
_vllm_hcu_file = _VllmHcuPath(_vllm_hcu_target.__file__).resolve()
assert _vllm_hcu_file.is_relative_to(_vllm_hcu_root), (
    f"vllm resolved outside target root: {_vllm_hcu_file} not under {_vllm_hcu_root}"
)
_vllm_hcu_expected_release = tuple(
    int(part) for part in _vllm_hcu_os.environ["VLLM_TARGET_RELEASE"].split(".")
)
assert _VllmHcuVersion(_vllm_hcu_target.__version__).release[:3] == (
    _vllm_hcu_expected_release
), (_vllm_hcu_target.__version__, _vllm_hcu_expected_release)
assert _VllmHcuVersion(_vllm_hcu_target_version).release[:3] == (
    _vllm_hcu_expected_release
), (_vllm_hcu_target_version, _vllm_hcu_expected_release)
assert "VLLM_V0251_SOURCE_ROOT" not in _vllm_hcu_os.environ
'''


def _run_fresh(code: str, *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["VLLM_PLUGINS"] = "__disabled__"
    env.pop("VLLM_V0251_SOURCE_ROOT", None)
    env["VLLM_SOURCE_ROOT"] = str(TARGET_VLLM_ROOT)
    env["VLLM_TARGET_RELEASE"] = ".".join(map(str, TARGET_RELEASE))
    env["PYTHONPATH"] = os.pathsep.join((str(TARGET_VLLM_ROOT), str(REPO)))
    return subprocess.run(
        [sys.executable, "-c", _TARGET_SOURCE_ASSERTION + code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def test_fresh_process_uses_current_target_release_source():
    result = _run_fresh(
        "import json,os,vllm; "
        "print(json.dumps({'file':vllm.__file__,'version':vllm.__version__,"
        "'source_root':os.environ['VLLM_SOURCE_ROOT']}))"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(payload["file"]).resolve().is_relative_to(TARGET_VLLM_ROOT)
    assert Version(payload["version"]).release[:3] == TARGET_RELEASE
    assert Path(payload["source_root"]).resolve() == TARGET_VLLM_ROOT


def test_worker_inventory_is_complete_explicit_and_dependency_ordered():
    replacements = worker_dispatcher.worker_module_exchange_names()
    callbacks = worker_dispatcher.worker_callback_names()

    assert replacements == (
        (
            "worker.op_opt.moe.runner.shared_experts",
            "vllm.model_executor.layers.fused_moe.runner.shared_experts",
            "vllm_hcu.model_executor.layers.fused_moe.shared_experts",
        ),
        (
            "worker.op_opt.moe.runner",
            "vllm.model_executor.layers.fused_moe.runner.moe_runner",
            "vllm_hcu.model_executor.layers.fused_moe.moe_runner",
        ),
        (
            "worker.op_opt.aiter_ops.hcu_runtime",
            "vllm._aiter_ops",
            "vllm_hcu.model_executor.layers.fused_moe.aiter_ops",
        ),
        (
            "worker.framework_opt.communicator.hcu_custom_allreduce_exchange",
            "vllm.distributed.device_communicators.custom_all_reduce",
            "vllm_hcu.distributed.device_communicators.custom_all_reduce",
        ),
    )
    assert callbacks
    assert len({patch_id for patch_id, _ in callbacks}) == len(callbacks)

    positions = {patch_id: index for index, (patch_id, _) in enumerate(callbacks)}
    assert positions["worker.op_opt.moe.config"] < positions[
        "worker.op_opt.moe.prepare_finalize.deepep_ht"
    ]
    assert positions["worker.op_opt.moe.utils.int8_expert_quant"] < positions[
        "worker.op_opt.moe.all2all_utils"
    ]
    assert positions["worker.op_opt.attention.hcu_layout_and_fused_qkv"] < positions[
        "worker.op_opt.attention.fused_qkv_public_export"
    ]
    assert worker_dispatcher._patch_features()[
        "worker.op_opt.qwen3.fused_rms_rope"
    ] == "always"
    assert worker_dispatcher._patch_features()[
        "worker.op_opt.quantization.lightop_autoawq"
    ] == "always"
    framework_order = (
        "worker.framework_opt.model_loader.static_eplb_preload",
        "worker.framework_opt.model_loader.static_expert_mapping",
        "worker.framework_opt.eplb.gloo_profile_reservation",
        "worker.framework_opt.dp.deepep_low_latency",
        "worker.framework_opt.forward_context.hcu_runtime_fields",
        "worker.framework_opt.communicator.base_custom_sp",
        "worker.framework_opt.communicator.pynccl_wrapper_all_to_all",
        "worker.framework_opt.communicator.pynccl_all_to_all",
        "worker.framework_opt.spec_decode.hcu_proposer",
        "worker.framework_opt.spec_decode.eagle_topk_buffer",
        "worker.framework_opt.dbo.deep_gemm_sms_capability",
        "worker.framework_opt.dbo.ubatch_metadata",
        "worker.framework_opt.communicator.deep_ep_runtime",
    )
    assert tuple(positions[name] for name in framework_order) == tuple(
        sorted(positions[name] for name in framework_order)
    )
    assert positions["worker.framework_opt.step5_eplb_state"] < positions[
        "worker.framework_opt.eplb.offline_expert_map"
    ]

    callback_specs = {
        spec.adapter
        for group in worker_dispatcher._ALL_CALLBACK_GROUPS
        for spec in group
    }
    replacement_specs = {
        spec.adapter
        for spec in (
            *worker_dispatcher._MOE_REPLACEMENTS,
            *worker_dispatcher._OP_REPLACEMENTS,
        )
    }
    inventoried_adapters = callback_specs | replacement_specs
    adapter_files = {
        ".".join(path.with_suffix("").parts)
        for root in (
            Path("vllm_hcu/patch/worker/core_fix"),
            Path("vllm_hcu/patch/worker/op_opt"),
            Path("vllm_hcu/patch/worker/op_opt/moe"),
            Path("vllm_hcu/patch/worker/framework_opt"),
        )
        for path in root.glob("patch_*.py")
    }
    assert inventoried_adapters == adapter_files

    source = Path(worker_dispatcher.__file__).read_text(encoding="utf-8")
    assert ".glob(" not in source
    assert ".rglob(" not in source
    assert "iterdir(" not in source
    assert "os.walk(" not in source


def test_pcp_model_state_dispatcher_inventory_is_always_enabled():
    patch_id = "worker.framework_opt.pcp.default_model_state_metadata"
    assert (
        patch_id,
        "vllm.v1.worker.gpu.model_states.default",
    ) in worker_dispatcher.worker_callback_names()
    assert worker_dispatcher._patch_features()[patch_id] == "always"


def test_offline_eplb_and_eplb_control_features_are_independent():
    offline_patch_ids = (
        "worker.framework_opt.model_loader.static_eplb_preload",
        "worker.framework_opt.model_loader.static_expert_mapping",
        "worker.framework_opt.eplb.gloo_profile_reservation",
    )
    lifecycle_patch_id = "worker.framework_opt.eplb.offline_expert_map"
    features = worker_dispatcher._patch_features()
    assert all(
        features[patch_id] == "offline_eplb"
        for patch_id in offline_patch_ids
    )
    assert features[lifecycle_patch_id] == "eplb_control"

    disabled = worker_dispatcher._feature_states(
        None, worker_dispatcher.HcuFeatureConfig()
    )
    static = worker_dispatcher._feature_states(
        None,
        worker_dispatcher.HcuFeatureConfig(expert_map_path="/tmp/map.json"),
    )
    record = worker_dispatcher._feature_states(
        None,
        worker_dispatcher.HcuFeatureConfig(
            expert_map_record_path="/tmp/record.json"
        ),
    )
    standalone_disable = worker_dispatcher._feature_states(
        None,
        worker_dispatcher.HcuFeatureConfig(eplb_disable_rearrange=True),
    )
    assert disabled["offline_eplb"] is False
    assert disabled["eplb_control"] is False
    assert static["offline_eplb"] is True
    assert static["eplb_control"] is True
    assert record["offline_eplb"] is True
    assert record["eplb_control"] is True
    assert standalone_disable["offline_eplb"] is False
    assert standalone_disable["eplb_control"] is True


def test_gpu_dp_sync_is_not_in_worker_callback_inventory() -> None:
    assert "worker.framework_opt.dp.gpu_deepep_low_latency" not in {
        patch_id
        for patch_id, _target in worker_dispatcher.worker_callback_names()
    }


def test_cold_replacement_metadata_matches_lazy_adapter_contracts():
    for spec in worker_dispatcher._COLD_REPLACEMENTS:
        adapter = importlib.import_module(spec.adapter)
        assert spec.patch_id == adapter.PATCH_ID
        if spec is worker_dispatcher._CUSTOM_ALLREDUCE_REPLACEMENT:
            assert spec.target_module == adapter.CUSTOM_ALLREDUCE_MODULE
            assert spec.replacement_module == adapter.HCU_CUSTOM_ALLREDUCE_MODULE
            assert spec.targets == (
                adapter.CUSTOM_ALLREDUCE_MODULE,
                adapter.HCU_CUSTOM_ALLREDUCE_MODULE,
            )
            assert spec.validate_with_adapter is False
        else:
            assert spec.target_module == adapter.TARGET_MODULE
            assert spec.replacement_module == adapter.REPLACEMENT_MODULE
            assert spec.targets == adapter.TARGETS
            assert spec.validate_with_adapter is True


def test_independent_worker_cold_prepare_installs_inside_atomic_batch(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []

    class FakeCoordinator:
        in_batch = False

        @contextmanager
        def registration_batch(self):
            self.in_batch = True
            events.append("batch-enter")
            try:
                yield self
            finally:
                events.append("batch-exit")
                self.in_batch = False

        def install(self):
            assert self.in_batch
            events.append("install")

    coordinator = FakeCoordinator()

    def register(value):
        assert value is coordinator and coordinator.in_batch
        events.append("cold")
        return []

    monkeypatch.setattr(
        worker_dispatcher,
        "_register_worker_cold_replacements",
        register,
    )
    assert worker_dispatcher._prepare_worker_cold_replacements(coordinator) == ()
    assert events == ["batch-enter", "install", "cold", "batch-exit"]


def test_prepare_is_lazy_narrow_idempotent_and_keeps_main_role():
    expected_callbacks = len(worker_dispatcher.worker_callback_names())
    expected_replacements = len(worker_dispatcher.worker_module_exchange_names())
    expected_total = expected_callbacks + expected_replacements
    result = _run_fresh(
        "import builtins,json,sys; "
        "from vllm_hcu.patch.worker import (prepare_worker_patches,"
        "worker_callback_names,worker_module_exchange_names); "
        "from vllm_hcu.patch.runtime_state import patch_report; "
        "old=builtins.__import__; "
        "targets={name for _,name in worker_callback_names()}|"
        "{name for _,name,_ in worker_module_exchange_names()}; "
        "business={'vllm_hcu.model_executor.layers.fused_moe.config_runtime',"
        "'vllm_hcu.model_executor.layers.fused_moe.router_runtime',"
        "'vllm_hcu.model_executor.layers.fused_moe.deepep_runtime',"
        "'vllm_hcu.model_executor.layers.fused_moe.aiter_runtime',"
        "'vllm_hcu.model_executor.layers.fused_moe.aiter_ops'}; "
        "initial_targets=sorted(targets & sys.modules.keys()); "
        "assert initial_targets==["
        "'vllm.distributed.device_communicators.base_device_communicator',"
        "'vllm.forward_context',"
        "'vllm.utils.deep_gemm',"
        "'vllm.v1.attention.backend',"
        "'vllm.v1.worker.dp_utils',"
        "'vllm.v1.worker.ubatch_utils'], initial_targets; "
        "assert not (business & sys.modules.keys()); "
        "first=prepare_worker_patches(); second=prepare_worker_patches(); "
        "print(json.dumps({'first':len(first),'second':len(second),"
        "'replacements':sum(item.action.value=='replacement' for item in first),"
        "'callbacks':sum(item.action.value=='callback' for item in first),"
        "'statuses':sorted({item.status for item in first}),"
        "'initial_targets_loaded':initial_targets,"
        "'targets_loaded':sorted(targets & sys.modules.keys()),"
        "'business_loaded':sorted(business & sys.modules.keys()),"
        "'runner_loaded':'vllm_hcu.model_executor.layers.fused_moe.moe_runner' "
        "in sys.modules,'shared_loaded':"
        "'vllm_hcu.model_executor.layers.fused_moe.shared_experts' in sys.modules,"
        "'builtins_same':old is builtins.__import__,"
        "'role':patch_report()['process_role']}))"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "first": expected_total,
        "second": expected_total,
        "replacements": expected_replacements,
        "callbacks": expected_callbacks,
        "statuses": ["applied", "armed"],
        "initial_targets_loaded": [
            "vllm.distributed.device_communicators.base_device_communicator",
            "vllm.forward_context",
            "vllm.utils.deep_gemm",
            "vllm.v1.attention.backend",
            "vllm.v1.worker.dp_utils",
            "vllm.v1.worker.ubatch_utils",
        ],
        "targets_loaded": [
            "vllm.distributed.device_communicators.base_device_communicator",
            "vllm.forward_context",
            "vllm.utils.deep_gemm",
            "vllm.v1.attention.backend",
            "vllm.v1.worker.dp_utils",
            "vllm.v1.worker.ubatch_utils",
        ],
        "business_loaded": [],
        "runner_loaded": False,
        "shared_loaded": False,
        "builtins_same": True,
        "role": "Main",
    }


def test_custom_ops_zero_does_not_import_fused_ple_ops():
    result = _run_fresh(
        "import json,os,sys; "
        "os.environ['VLLM_HCU_USE_CUSTOM_OPS']='0'; "
        "from vllm_hcu.patch.platform import apply_platform_patches; "
        "from vllm_hcu.patch.worker import prepare_worker_patches; "
        "apply_platform_patches(); prepare_worker_patches(); "
        "names={'ops':'vllm_hcu.models.qwen4_exp.common.ops.ple',"
        "'replacement':'vllm_hcu.models.qwen4_exp.amd.ple_layer'}; "
        "print(json.dumps({key:value in sys.modules for key,value in names.items()}))"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "ops": False,
        "replacement": False,
    }


def test_official_ple_fallback_remains_importable():
    result = _run_fresh(
        "import importlib,json,os,sys; "
        "os.environ['VLLM_HCU_USE_CUSTOM_OPS']='0'; "
        "from vllm_hcu.patch.platform import apply_platform_patches; "
        "from vllm_hcu.patch.worker import prepare_worker_patches; "
        "apply_platform_patches(); prepare_worker_patches(); "
        "module=importlib.import_module('vllm.models.qwen4_exp.amd.ple_layer'); "
        "model=importlib.import_module('vllm.models.qwen4_exp.amd.model'); "
        "print(json.dumps({'name':module.__name__,"
        "'official':not hasattr(module,'_vllm_hcu_qwen4_exp_ple_conv_applied'),"
        "'model_fused':hasattr(model,'_vllm_hcu_qwen4_exp_fused_ple_applied'),"
        "'ops_loaded':'vllm_hcu.models.qwen4_exp.common.ops.ple' in sys.modules,"
        "'replacement_loaded':'vllm_hcu.models.qwen4_exp.amd.ple_layer' in sys.modules}))",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "name": "vllm.models.qwen4_exp.amd.ple_layer",
        "official": True,
        "model_fused": False,
        "ops_loaded": False,
        "replacement_loaded": False,
    }


def test_apply_binds_pickled_sidecar_feature_state_and_worker_report():
    expected_worker_patches = len(worker_dispatcher.worker_callback_names()) + len(
        worker_dispatcher.worker_module_exchange_names()
    )
    result = _run_fresh(
        "import json,os,pickle; from types import SimpleNamespace; "
        "CompilationConfig=type('CompilationConfig',(),{}); "
        "from vllm_hcu.patch.worker import apply_worker_patches; "
        "from vllm_hcu.patch.runtime_state import patch_report; "
        "config=SimpleNamespace(additional_config={'hcu':{"
        "'enable_lightly_cp':True,'enable_lightly_cplb':True,"
        "'enable_custom_sp':True,'enable_multi_layers_mtp':True,"
        "'moe_backend':'deep_gemm'}},"
        "compilation_config=CompilationConfig(),parallel_config=SimpleNamespace("
        "all2all_backend='deepep_low_latency')); "
        "config=pickle.loads(pickle.dumps(config)); "
        "apply_worker_patches(config); apply_worker_patches(config); "
        "report=patch_report(); patches=report['patches']; "
        "worker_patches={name:value for name,value in patches.items() if "
        "name.startswith('worker.')}; "
        "selected=['worker.op_opt.mla.lightly_cp_wrapper',"
        "'worker.framework_opt.communicator.base_custom_sp',"
        "'worker.framework_opt.spec_decode.eagle_topk_buffer',"
        "'worker.op_opt.moe.oracle.fp8_dpsk',"
        "'worker.op_opt.moe.prepare_finalize.deepep_ll']; "
        "print(json.dumps({'pid':report['pid'],'actual_pid':os.getpid(),"
        "'role':report['process_role'],'count':len(worker_patches),"
        "'selected':{name:[patches[name]['status'],"
        "patches[name]['feature_enabled']] for name in selected},"
        "'pynccl':[patches["
        "'worker.framework_opt.communicator.pynccl_wrapper_all_to_all']['status'],"
        "patches['worker.framework_opt.communicator.pynccl_wrapper_all_to_all']"
        "['feature_enabled']]}))"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["pid"] == payload["actual_pid"]
    assert payload["role"] == "Worker"
    assert payload["count"] == expected_worker_patches
    assert payload["selected"] == {
        "worker.op_opt.mla.lightly_cp_wrapper": ["armed", True],
        "worker.framework_opt.communicator.base_custom_sp": ["applied", True],
        "worker.framework_opt.spec_decode.eagle_topk_buffer": ["armed", True],
        "worker.op_opt.moe.oracle.fp8_dpsk": ["armed", True],
        "worker.op_opt.moe.prepare_finalize.deepep_ll": ["armed", True],
    }
    assert payload["pynccl"] == ["armed", False]


def test_pickled_worker_config_rebinds_custom_sp_before_real_adjustment():
    result = _run_fresh(
        "import json,pickle; from types import SimpleNamespace; "
        "from vllm_hcu.patch import apply_platform_patches; "
        "apply_platform_patches(); "
        "from vllm.config.compilation import CompilationConfig; "
        "from vllm_hcu.patch.config import HcuFeatureConfig; "
        "from vllm_hcu.patch.worker import apply_worker_patches; "
        "sizes=[1,2,3,4,5,6,7,8,9,10,12,16]; "
        "make=lambda enabled:pickle.loads(pickle.dumps(SimpleNamespace("
        "additional_config={'hcu':HcuFeatureConfig("
        "enable_custom_sp=enabled).to_dict()},"
        "compilation_config=CompilationConfig(cudagraph_capture_sizes=list(sizes),"
        "max_cudagraph_capture_size=16),parallel_config=SimpleNamespace("
        "all2all_backend='allgather_reducescatter')))); "
        "enabled=make(True); apply_worker_patches(enabled); "
        "enabled.compilation_config.adjust_cudagraph_sizes_for_spec_decode(2,4); "
        "disabled=make(False); apply_worker_patches(disabled); "
        "disabled.compilation_config.adjust_cudagraph_sizes_for_spec_decode(2,4); "
        "print(json.dumps({'enabled':enabled.compilation_config."
        "cudagraph_capture_sizes,'disabled':disabled.compilation_config."
        "cudagraph_capture_sizes,'enabled_sp_after':enabled.compilation_config."
        "pass_config.enable_sp,'disabled_sp_after':disabled.compilation_config."
        "pass_config.enable_sp}))"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "enabled": [4, 8, 12, 16],
        "disabled": [2, 4, 6, 8, 10, 12, 16],
        "enabled_sp_after": False,
        "disabled_sp_after": None,
    }


def test_apply_orders_platform_role_sidecar_prepare_and_feature_binding(
    monkeypatch: pytest.MonkeyPatch,
):
    events: list[str] = []

    class FakeCoordinator:
        def set_feature_enabled(self, patch_id: str, enabled: bool):
            assert patch_id == "worker.test.always"
            assert enabled is True
            events.append("bind")

        def registrations(self):
            return ()

        def drain_ready_callbacks(self):
            events.append("drain")

    fake_platform = ModuleType("vllm_hcu.patch.platform")
    fake_platform.apply_platform_patches = lambda: events.append("platform")
    monkeypatch.setitem(
        sys.modules,
        "vllm_hcu.patch.platform",
        fake_platform,
    )
    monkeypatch.setattr(
        worker_dispatcher,
        "set_process_role",
        lambda role: events.append(f"role:{role}"),
    )

    def get_config(value: object):
        events.append("sidecar")
        return worker_dispatcher.HcuFeatureConfig(deepep_auto=True)

    monkeypatch.setattr(worker_dispatcher, "get_hcu_config", get_config)
    monkeypatch.setattr(
        worker_dispatcher,
        "_bind_deserialized_hcu_config",
        lambda value: events.append("sidecar-bind")
        or worker_dispatcher.HcuFeatureConfig(deepep_auto=True),
    )
    monkeypatch.setattr(
        worker_dispatcher,
        "prepare_worker_patches",
        lambda: events.append("prepare"),
    )

    def patch_features():
        events.append("inventory")
        return {"worker.test.always": "always"}

    monkeypatch.setattr(worker_dispatcher, "_patch_features", patch_features)
    monkeypatch.setattr(
        worker_dispatcher,
        "_raise_latched_or_required_failures",
        lambda coordinator: events.append("validate"),
    )
    monkeypatch.setattr(worker_dispatcher, "IMPORT_COORDINATOR", FakeCoordinator())

    config = SimpleNamespace(parallel_config=SimpleNamespace())
    worker_dispatcher.apply_worker_patches(config)
    assert config.parallel_config._vllm_hcu_deepep_auto is True
    assert events == [
        "platform",
        "role:Worker",
        "sidecar",
        "sidecar-bind",
        "prepare",
        "inventory",
        "bind",
        "drain",
        "validate",
    ]


def test_worker_boundary_drains_callbacks_deferred_while_target_imported() -> None:
    """A callback armed during its target's import must run at the boundary.

    The coordinator deliberately keeps such registrations armed while
    ``ModuleSpec._initializing`` is true (patching a partially executed
    module is unsafe) and expects a later lifecycle boundary to drain.  The
    platform phase drains before the Worker callbacks exist, so the Worker
    boundary has to drain as well or an always-on callback (e.g. the K3 KDA
    block-table-reuse wrapper) silently never runs.
    """

    name = "hcu_worker_dispatcher_deferred_target"
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    module = ModuleType(name)
    spec = importlib.machinery.ModuleSpec(name, loader=None)
    spec._initializing = True
    module.__spec__ = spec
    sys.modules[name] = module
    calls: list[ModuleType] = []

    coordinator.register_callback(
        "worker.test.deferred",
        name,
        calls.append,
        targets=f"{name}.TARGET",
    )
    # Capture the evidence logger's records directly (a dedicated handler, not
    # caplog's root handler, so the assertion does not depend on the vllm
    # logger's propagation configuration and cannot see a record twice).
    evidence_logger = logging.getLogger("vllm.hcu.worker")
    captured: list[logging.LogRecord] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    capture = _CaptureHandler()
    evidence_logger.addHandler(capture)
    try:
        # nothing is applied while the target spec is still executing
        assert calls == []
        spec._initializing = False
        worker_dispatcher.validate_worker_patches(
            require_applied=False, coordinator=coordinator
        )
        assert calls == [module]
        late_warnings = [
            record
            for record in captured
            if record.name == "vllm.hcu.worker"
            and "applied late" in record.getMessage()
        ]
        assert len(late_warnings) == 1
        assert "worker.test.deferred" in late_warnings[0].getMessage()
        # the drain is idempotent: an applied callback is never re-run and the
        # late-application warning is not repeated
        worker_dispatcher.validate_worker_patches(
            require_applied=False, coordinator=coordinator
        )
        assert calls == [module]
        assert len(
            [
                record
                for record in captured
                if record.name == "vllm.hcu.worker"
                and "applied late" in record.getMessage()
            ]
        ) == 1
    finally:
        evidence_logger.removeHandler(capture)
        sys.modules.pop(name, None)
        coordinator.reset_for_tests()


def test_worker_boundary_rejects_required_chain_applied_late() -> None:
    """A required chain drained only at the terminal boundary fails closed.

    ``require_applied=True`` promises to reject an enabled required chain that
    did not reach its construction-time patches.  Applying it after the
    model/communicator graph loaded cannot be trusted to reproduce the
    construction-time effect, so the terminal drain must raise instead of
    accepting a half-effective chain.
    """

    name = "hcu_worker_dispatcher_late_required_target"
    required_id = "worker.framework_opt.forward_context.hcu_runtime_fields"
    assert required_id in worker_dispatcher._REQUIRED_TERMINAL_IDS
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    module = ModuleType(name)
    spec = importlib.machinery.ModuleSpec(name, loader=None)
    spec._initializing = True
    module.__spec__ = spec
    sys.modules[name] = module
    calls: list[ModuleType] = []

    coordinator.register_callback(
        required_id,
        name,
        calls.append,
        targets=f"{name}.TARGET",
        feature_enabled=True,
    )
    try:
        assert calls == []
        spec._initializing = False
        with pytest.raises(RuntimeError, match="applied only late.*not guaranteed"):
            worker_dispatcher.validate_worker_patches(
                require_applied=True, coordinator=coordinator
            )
        # the callback did run (the late drain is not skipped) but its late
        # application is rejected for the required chain
        assert calls == [module]
        # without the fail-closed contract the same boundary is tolerated
        worker_dispatcher.validate_worker_patches(
            require_applied=False, coordinator=coordinator
        )
        assert calls == [module]
    finally:
        sys.modules.pop(name, None)
        coordinator.reset_for_tests()


def test_worker_boundary_fails_closed_on_latched_deferred_callback() -> None:
    """A deferred callback that raises is latched, and the drain fails closed."""

    name = "hcu_worker_dispatcher_deferred_failure_target"
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    module = ModuleType(name)
    spec = importlib.machinery.ModuleSpec(name, loader=None)
    spec._initializing = True
    module.__spec__ = spec
    sys.modules[name] = module
    calls: list[ModuleType] = []

    def failing_callback(value: ModuleType) -> None:
        calls.append(value)
        raise RuntimeError("deferred callback boom")

    coordinator.register_callback(
        "worker.test.deferred_failure",
        name,
        failing_callback,
        targets=f"{name}.TARGET",
    )
    try:
        spec._initializing = False
        # the apply path surfaces the adapter's own error and latches it
        with pytest.raises(RuntimeError, match="deferred callback boom"):
            worker_dispatcher.validate_worker_patches(
                require_applied=False, coordinator=coordinator
            )
        assert calls == [module]
        # a latched patch is never retried; the next drain fails closed
        with pytest.raises(LatchedPatchError, match="previously failed"):
            worker_dispatcher.validate_worker_patches(
                require_applied=False, coordinator=coordinator
            )
        assert calls == [module]
    finally:
        sys.modules.pop(name, None)
        coordinator.reset_for_tests()


def test_terminal_validation_rejects_enabled_armed_but_allows_feature_off():
    patch_id = "worker.op_opt.mla.lightly_cp_wrapper"
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    coordinator.register_callback(
        patch_id,
        "hcu_worker_dispatcher_terminal_target",
        lambda module: None,
        targets="hcu_worker_dispatcher_terminal_target.MLA",
        feature_enabled=True,
    )
    try:
        with pytest.raises(RuntimeError, match="did not reach.*required terminal"):
            worker_dispatcher.validate_worker_patches(
                require_applied=True, coordinator=coordinator
            )
        # Before model import the same enabled callback is allowed to be armed.
        worker_dispatcher.validate_worker_patches(
            require_applied=False, coordinator=coordinator
        )
        coordinator.set_feature_enabled(patch_id, False)
        worker_dispatcher.validate_worker_patches(
            require_applied=True, coordinator=coordinator
        )
    finally:
        coordinator.reset_for_tests()


def test_cold_moe_replacements_validate_once_and_preempt_official_modules():
    result = _run_fresh(
        "import builtins,importlib,json; "
        "from vllm_hcu.patch.worker import apply_worker_patches; "
        "from vllm_hcu.patch.runtime_state import patch_report; "
        "old=builtins.__import__; apply_worker_patches(); "
        "shared=importlib.import_module("
        "'vllm.model_executor.layers.fused_moe.runner.shared_experts'); "
        "runner=importlib.import_module("
        "'vllm.model_executor.layers.fused_moe.runner.moe_runner'); "
        "patches=patch_report()['patches']; "
        "print(json.dumps({'shared_name':shared.__name__,"
        "'runner_name':runner.__name__,'shared_status':patches["
        "'worker.op_opt.moe.runner.shared_experts']['status'],"
        "'runner_status':patches['worker.op_opt.moe.runner']['status'],"
        "'forward_status':patches["
        "'worker.framework_opt.forward_context.hcu_runtime_fields']['status'],"
        "'builtins_same':old is builtins.__import__}))",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "shared_name": "vllm_hcu.model_executor.layers.fused_moe.shared_experts",
        "runner_name": "vllm_hcu.model_executor.layers.fused_moe.moe_runner",
        "shared_status": "applied",
        "runner_status": "applied",
        "forward_status": "applied",
        "builtins_same": True,
    }


def test_aiter_cold_replacement_preempts_official_registration():
    result = _run_fresh(
        """
import importlib
import importlib.abc
import importlib.util
import json
import sys

from vllm_hcu.patch.import_coordinator import (
    IMPORT_COORDINATOR,
    ModuleReloadBlockedError,
)
from vllm_hcu.patch.runtime_state import patch_report
from vllm_hcu.patch.platform import apply_platform_patches


class TrapLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        trap.executed += 1
        raise AssertionError("official vllm._aiter_ops body executed")


class TrapFinder(importlib.abc.MetaPathFinder):
    consulted = 0
    executed = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm._aiter_ops":
            return None
        self.consulted += 1
        return importlib.util.spec_from_loader(fullname, TrapLoader())


# Platform discovery must pre-arm this import-time custom-op module even when
# no general/worker plugin has configured post-import callbacks yet.
apply_platform_patches()
replacement = "vllm_hcu.model_executor.layers.fused_moe.aiter_ops"
assert replacement not in sys.modules
trap = TrapFinder()
index = sys.meta_path.index(IMPORT_COORDINATOR)
sys.meta_path.insert(index + 1, trap)
module = importlib.import_module("vllm._aiter_ops")
replacement_name = module.__name__
replacement_file = module.__file__
blocked = False
try:
    importlib.reload(module)
except ModuleReloadBlockedError:
    blocked = True
record = patch_report()["patches"]["worker.op_opt.aiter_ops.hcu_runtime"]
print(
    json.dumps(
        {
            "name": replacement_name,
            "file": replacement_file,
            "marker": module._vllm_hcu_aiter_ops_replacement,
            "validated": module._vllm_hcu_aiter_ops_replacement_validated,
            "register_calls": module._HCU_REGISTER_OPS_CALLS,
            "official_consulted": trap.consulted,
            "official_executed": trap.executed,
            "blocked": blocked,
            "status": record["status"],
        }
    )
)
""",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["name"] == (
        "vllm_hcu.model_executor.layers.fused_moe.aiter_ops"
    )
    assert payload["file"].endswith(
        "vllm_hcu/model_executor/layers/fused_moe/aiter_ops.py"
    )
    assert payload["marker"] is True
    assert payload["validated"] is True
    assert payload["register_calls"] == 1
    assert payload["official_consulted"] == 0
    assert payload["official_executed"] == 0
    assert payload["blocked"] is True
    assert payload["status"] == "applied"


def test_aiter_late_official_import_fails_closed():
    result = _run_fresh(
        """
import importlib
import json

from vllm_hcu.patch.import_coordinator import LateModuleReplacementError

official = importlib.import_module("vllm._aiter_ops")
failed = False
try:
    from vllm_hcu.patch.worker import prepare_worker_patches

    prepare_worker_patches()
except LateModuleReplacementError:
    failed = True
print(
    json.dumps(
        {
            "official_name": official.__name__,
            "failed": failed,
            "hcu_marker": getattr(
                official, "_vllm_hcu_aiter_ops_replacement", False
            ),
        }
    )
)
""",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "official_name": "vllm._aiter_ops",
        "failed": True,
        "hcu_marker": False,
    }


def test_optional_capability_is_skipped_then_explicit_request_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
):
    patch_id = "worker.framework_opt.communicator.pynccl_wrapper_all_to_all"
    module_name = "hcu_worker_dispatcher_optional_target"
    target = ModuleType(module_name)
    sys.modules[module_name] = target
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    adapter = ModuleType("hcu_worker_dispatcher_optional_adapter")

    def apply_to_module(module: ModuleType, *, required: bool = False) -> bool:
        module._vllm_hcu_pynccl_all_to_all_probe = "RCCL symbol absent"
        if required:
            raise RuntimeError("explicitly requested but unavailable")
        return False

    adapter.apply_to_module = apply_to_module
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(worker_dispatcher, "_load_adapter", lambda name: adapter)
            callback = worker_dispatcher._callback_for(
                "hcu_worker_dispatcher_optional_adapter",
                True,
                coordinator,
                patch_id,
            )
            registration = coordinator.register_callback(
                patch_id,
                module_name,
                callback,
                targets=f"{module_name}.ncclAllToAll",
                feature_enabled=False,
            )
        assert registration.status == PatchStatus.SKIPPED.value
        assert "RCCL symbol absent" in (
            coordinator._registry.get(patch_id).failure_reason or ""
        )
        coordinator.set_feature_enabled(patch_id, True)
        with pytest.raises(RuntimeError, match="requires patch"):
            worker_dispatcher._raise_latched_or_required_failures(coordinator)
    finally:
        coordinator.reset_for_tests()
        sys.modules.pop(module_name, None)
        worker_dispatcher._callback_for.cache_clear()


def test_required_callback_post_validation_failure_is_latched(
    monkeypatch: pytest.MonkeyPatch,
):
    patch_id = "worker.core_fix.gpt_oss.rocm_unquantized_gemm_layout"
    module_name = "hcu_worker_dispatcher_bad_marker_target"
    target = ModuleType(module_name)
    sys.modules[module_name] = target
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    adapter = ModuleType("hcu_worker_dispatcher_bad_marker_adapter")
    calls = 0

    def apply_to_module(module: ModuleType) -> bool:
        nonlocal calls
        calls += 1
        return True

    adapter.apply_to_module = apply_to_module
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(worker_dispatcher, "_load_adapter", lambda name: adapter)
            callback = worker_dispatcher._callback_for(
                adapter.__name__, False, coordinator, patch_id
            )
            with pytest.raises(RuntimeError, match="reapplied"):
                coordinator.register_callback(
                    patch_id,
                    module_name,
                    callback,
                    targets=f"{module_name}.required_symbol",
                )
        assert calls == 2
        record = coordinator._registry.get(patch_id)
        assert record is not None and record.status is PatchStatus.FAILED
        with pytest.raises(LatchedPatchError, match="required worker patch"):
            worker_dispatcher._raise_latched_or_required_failures(coordinator)
    finally:
        coordinator.reset_for_tests()
        sys.modules.pop(module_name, None)
        worker_dispatcher._callback_for.cache_clear()


def test_invalid_spawned_sidecar_fails_before_worker_registration():
    result = _run_fresh(
        "from types import SimpleNamespace; "
        "from vllm_hcu.patch.worker import apply_worker_patches; "
        "apply_worker_patches(SimpleNamespace(additional_config={'hcu':{"
        "'enable_lightly_cp':False,'enable_lightly_cplb':True}}))"
    )
    assert result.returncode != 0
    assert "enable_lightly_cplb requires enable_lightly_cp" in result.stderr


def test_pcp_model_state_adapter_matches_exact_v0251_target():
    result = _run_fresh(
        """
import inspect
import json

from vllm.v1.worker.gpu.model_states import default
from vllm_hcu.patch.worker.framework_opt import patch_pcp_model_state

before = str(inspect.signature(default.DefaultModelState.prepare_attn))
first = patch_pcp_model_state.apply_to_module(default)
second = patch_pcp_model_state.apply_to_module(default)
after = str(inspect.signature(default.DefaultModelState.prepare_attn))
print(json.dumps({
    "first": first,
    "second": second,
    "signature_preserved": before == after,
}))
""",
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {
        "first": True,
        "second": False,
        "signature_preserved": True,
    }
