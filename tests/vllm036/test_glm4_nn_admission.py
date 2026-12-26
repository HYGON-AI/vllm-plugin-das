"""CPU-only GLM4 admission contracts without Core, Torch or device imports."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


class _Config(SimpleNamespace):
    pass


@pytest.mark.parametrize("master,disabled,required", [
    ("0", "", False), ("0", "", True), ("1", "", True),
    ("1", "glm4_linear_nn", True), (None, "", True),
])
def test_glm4_required_capability_matches_registration(monkeypatch, master, disabled, required):
    # Source CI has neither wheel. Keep installed-tier import checks untouched.
    if os.environ.get("HCU_V036_VERIFY_INSTALLED") == "0":
        monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2] / "adapter_extension/src")
        if root := os.environ.get("HCU_ADAPTER_SOURCE_ROOT"):
            assert (Path(root) / "hcu_adapter/extensions.py").is_file()
            monkeypatch.syspath_prepend(root)
    from hcu_adapter import model_load
    from hcu_adapter.bridges import vllm as host
    from hcu_adapter.extensions import (
        ExtensionContext, ExtensionStatus, RequiredExtensionError, activate_extensions,
    )
    from hcu_vllm_das import glm4_nn as owner

    envs = SimpleNamespace(environment_variables={})
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setattr(model_load, "_callbacks", model_load._Callbacks())
    monkeypatch.setattr(owner, "_active", False)
    monkeypatch.setattr(owner, "_compile_publication", None)
    monkeypatch.setattr(owner, "_layout_publications", {})
    if master is None:
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("HCU_DISABLE_OPS", disabled)
    key = "HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES"
    monkeypatch.setenv(key, owner.OWNER if required else "")
    context = ExtensionContext("0.0.1", "0.36.0", requested_capabilities=host._required_names(key))
    point = SimpleNamespace(name="das_hcu_glm4_nn", load=lambda: owner.extension_spec)
    expected = master != "0" and not disabled
    if required and not expected:
        with pytest.raises(RequiredExtensionError, match=owner.OWNER) as error:
            activate_extensions(context, [point])
        report, = error.value.reports
    else:
        report, = activate_extensions(context, [point])
    assert report.status is ExtensionStatus.ACTIVE
    assert (owner.OWNER in report.capabilities) == expected
    assert (owner.OWNER in model_load._callbacks.callbacks) == expected
    assert envs.environment_variables[owner.FACTOR]().startswith(f"glm4-nn-v1:{expected}:")
    owner.check_health()


@pytest.fixture
def admission(monkeypatch):
    names = (
        "torch", "hcu_adapter", "hcu_adapter.extensions", "hcu_adapter.bridges",
        "hcu_adapter.bridges.vllm", "vllm", "vllm.envs", "vllm.model_executor",
        "vllm.model_executor.layers", "vllm.model_executor.layers.linear",
    )
    modules = {name: ModuleType(name) for name in names}
    for name, module in modules.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    modules["hcu_adapter.extensions"].ExtensionContext = SimpleNamespace
    modules["hcu_adapter.extensions"].ExtensionSpec = object
    modules["torch"].bfloat16 = object()
    modules["vllm.envs"].VLLM_BATCH_INVARIANT = False
    detector = Mock(return_value=SimpleNamespace(detected=True, architecture="gfx936"))
    modules["hcu_adapter.bridges.vllm"].detect_hcu = detector
    linear = modules["vllm.model_executor.layers.linear"]
    linear.LinearBase = type("LinearBase", (), {})
    linear.UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})
    source = (Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
              / "hcu_vllm_das" / "glm4_nn.py")
    package = ModuleType("_glm4_nn_admission")
    package.__path__ = [str(source.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    spec = importlib.util.spec_from_file_location(f"{package.__name__}.glm4_nn", source)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    pack = Mock(return_value=True)
    monkeypatch.setattr(policy, "pack_linear", pack)
    exporter = Mock()
    monkeypatch.setattr(policy, "_install_sharded_state_export", exporter)
    config = _Config(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm4"),
                                     quantization=None, dtype=modules["torch"].bfloat16,
                                     runner_type="generate"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    return SimpleNamespace(policy=policy, detector=detector, pack=pack, exporter=exporter, linear=linear,
                           envs=modules["vllm.envs"], config=config,
                           context=SimpleNamespace(vllm_config=config))


@pytest.mark.parametrize("layout", ["root", "infra"])
@pytest.mark.parametrize("master,disabled", [(None, False), ('1', True), ('0', False)])
def test_activation_resolves_adapter_kill_switch(admission, monkeypatch, layout, master, disabled):
    if master is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    policy = admission.policy
    admission.envs.environment_variables = {}
    if layout == "infra":
        monkeypatch.setitem(sys.modules, "hcu_adapter.infra", ModuleType("hcu_adapter.infra"))
        owner = "hcu_adapter.infra.kill_switch"
    else:
        monkeypatch.delitem(sys.modules, "hcu_adapter.infra", raising=False)
        monkeypatch.delitem(sys.modules, "hcu_adapter.infra.kill_switch", raising=False)
        owner = "hcu_adapter.kill_switch"
    switch = ModuleType(owner)
    switch.op_disabled = Mock(return_value=disabled)
    monkeypatch.setitem(sys.modules, owner, switch)
    bridge = ModuleType("hcu_adapter.bridges.vllm_model_load")
    bridge.register_post_model_load = Mock()
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    monkeypatch.setitem(sys.modules, f"{policy.__package__}.nn_export", SimpleNamespace(check_health=Mock()))

    policy.activate(SimpleNamespace(vllm_version="0.36.0"))
    policy.check_health()

    if master == '0':
        switch.op_disabled.assert_not_called()
    else:
        switch.op_disabled.assert_called_with("glm4_linear_nn")
    assert admission.envs.environment_variables[policy.FACTOR]() == policy.identity()
    if disabled or master == '0':
        bridge.register_post_model_load.assert_not_called()
    else:
        bridge.register_post_model_load.assert_called_once_with(
            policy.OWNER, policy.after_load, applies_to=policy.applies_to,
        )


@pytest.mark.parametrize("detected,architecture", [
    (True, "gfx938"), (True, "gfx90a"), (False, "gfx936"), (False, None),
])
@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_non_admitted_hardware_preserves_core_modes(
    admission, detected, architecture, batch_invariant, pipeline_parallel_size,
):
    admission.detector.return_value = SimpleNamespace(
        detected=detected, architecture=architecture,
    )
    admission.envs.VLLM_BATCH_INVARIANT = batch_invariant
    admission.config.parallel_config.pipeline_parallel_size = pipeline_parallel_size

    admission.policy.after_load(admission.context)

    admission.detector.assert_called_once_with()
    admission.pack.assert_not_called()


@pytest.mark.parametrize("batch_invariant,pipeline_parallel_size", [
    (True, 1), (False, 2), (True, 2),
])
def test_gfx936_preserves_core_for_unsupported_nn_modes(
    admission, batch_invariant, pipeline_parallel_size,
):
    admission.envs.VLLM_BATCH_INVARIANT = batch_invariant
    admission.config.parallel_config.pipeline_parallel_size = pipeline_parallel_size

    admission.config.additional_config = {"unrelated": "preserved"}
    assert not admission.policy.applies_to(admission.context)
    admission.policy.after_load(admission.context)

    admission.pack.assert_not_called()
    admission.exporter.assert_not_called()
    assert admission.config.additional_config == {"unrelated": "preserved"}
    assert not admission.policy._layout_publications


def test_admitted_gfx936_pp1_still_packs_core_linear(admission):
    def official_gemm():
        pass

    official_gemm.__module__ = "vllm.model_executor.layers.utils"
    layer = admission.linear.LinearBase()
    layer.quant_method = admission.linear.UnquantizedLinearMethod()
    layer.quant_method._gemm_impl = official_gemm
    layer.weight = SimpleNamespace(is_cuda=True,
                                   dtype=admission.config.model_config.dtype)
    model = SimpleNamespace(named_modules=lambda: [("projection", layer)])
    admission.context.worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))

    admission.policy.after_load(admission.context)

    admission.pack.assert_called_once_with(layer)
    admission.exporter.assert_called_once_with(admission.context.worker)
    assert admission.config.additional_config[admission.policy.LAYOUT_CONFIG]['layers'] == ['projection']


@pytest.mark.parametrize('mode', [None, 'zero_copy', 'copy'])
def test_ipc_shared_storage_is_not_repacked(admission, mode):
    options = {} if mode is None else {'mode': mode}
    admission.config.load_config = SimpleNamespace(
        load_format='ipc_cache', model_loader_extra_config=options)
    assert admission.policy.applies_to(admission.context) == (mode == 'copy')
    if mode != 'copy':
        admission.policy.after_load(admission.context)
        admission.pack.assert_not_called()
        admission.exporter.assert_not_called()
        admission.detector.assert_not_called()


@pytest.mark.parametrize("include_resident", [False, True])
def test_uva_marked_layers_keep_core_dispatch_with_or_without_resident_weights(
    admission, include_resident,
):
    class OffloadedWeight:
        _vllm_is_uva_offloaded = True

        @property
        def is_cuda(self):
            pytest.fail("offloaded weight reached NN device validation")

    offloaded = admission.linear.LinearBase()
    offloaded.weight = OffloadedWeight()
    layers = [("offloaded", offloaded)]
    if include_resident:
        resident = admission.linear.LinearBase()
        resident.quant_method = admission.linear.UnquantizedLinearMethod()
        official_gemm = Mock()
        official_gemm.__module__ = "vllm.model_executor.layers.utils"
        resident.quant_method._gemm_impl = official_gemm
        resident.weight = SimpleNamespace(is_cuda=True,
                                         dtype=admission.config.model_config.dtype)
        layers.append(("resident", resident))
    model = SimpleNamespace(named_modules=lambda: layers)
    admission.context.worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))

    admission.policy.after_load(admission.context)

    if include_resident:
        admission.pack.assert_called_once_with(resident)
        admission.exporter.assert_called_once_with(admission.context.worker)
    else:
        admission.pack.assert_not_called()
        admission.exporter.assert_not_called()


@pytest.mark.parametrize("excluded", ["model", "quantization", "dtype", "sleep"])
def test_other_model_contracts_return_before_hardware_admission(admission, excluded):
    model = admission.config.model_config
    if excluded == "model":
        model.hf_config.model_type = "other"
    elif excluded == "quantization":
        model.quantization = "compressed-tensors"
    elif excluded == "sleep":
        model.enable_sleep_mode = True
    else:
        model.dtype = object()

    admission.policy.after_load(admission.context)

    admission.detector.assert_not_called()
    admission.pack.assert_not_called()
    admission.exporter.assert_not_called()


@pytest.mark.parametrize("cpu_offload_gb,offload_group_size", [(1, 0), (0, 1), (1, 1)])
def test_weight_offload_preserves_core_before_hardware_or_model_access(
    admission, cpu_offload_gb, offload_group_size,
):
    admission.config.offload_config = SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=cpu_offload_gb),
        prefetch=SimpleNamespace(offload_group_size=offload_group_size),
    )

    admission.policy.after_load(admission.context)

    admission.detector.assert_not_called()
    admission.pack.assert_not_called()
    admission.exporter.assert_not_called()


def test_disabled_weight_offload_still_admits_nn(admission):
    admission.config.offload_config = SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=0),
        prefetch=SimpleNamespace(offload_group_size=0),
    )

    assert admission.policy.applies_to(admission.context)

    admission.detector.assert_called_once_with()


@pytest.mark.parametrize("runner_type", ["pooling", "draft", None])
def test_non_generation_runner_preserves_core_before_hardware_or_model_access(
    admission, runner_type,
):
    admission.config.model_config.runner_type = runner_type

    assert not admission.policy.applies_to(admission.context)
    admission.policy.after_load(admission.context)

    admission.detector.assert_not_called()
    admission.pack.assert_not_called()
    admission.exporter.assert_not_called()


def test_reproduction_recipe_shares_one_serving_and_evaluation_port():
    import shlex

    source = (Path(__file__).resolve().parents[2] / "skills"
              / "upgrading-vllm-hcu-upstream-first/references/glm4-linear-nn.md")
    text = source.read_text()
    serve = shlex.split(next(line.strip() for line in text.splitlines()
                             if line.strip().startswith("vllm serve ")))
    evaluate = shlex.split(next(line.strip() for line in text.splitlines()
                                if line.strip().startswith("evalscope eval ")))
    assert serve[serve.index("--port") + 1] == "${GLM4_PORT}"
    assert evaluate[evaluate.index("--api-url") + 1] == "http://127.0.0.1:${GLM4_PORT}/v1"
    assert text.count('export GLM4_PORT="${GLM4_PORT:-8202}"') == 2
