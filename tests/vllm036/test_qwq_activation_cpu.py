"""CPU publication contracts using the real Adapter lifecycle and OS fork."""
import importlib.util
import multiprocessing
from pathlib import Path
import sys
import traceback
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def activation(monkeypatch):
    from hcu_adapter.extensions import (
        ExtensionCommitError, ExtensionContext, ExtensionStatus, activate_extensions,
    )
    from hcu_vllm_das import qwen2_registry
    from hcu_vllm_das.adapter_api import adapter_module

    monkeypatch.setattr(qwen2_registry, "_publication", None)
    monkeypatch.setattr(qwen2_registry, "_routes", {})
    monkeypatch.setattr(qwen2_registry, "_lifecycle", adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
        runtime_action="qwen2-model-registry", error_type=ExtensionCommitError,
    ))

    registrations = []
    registry = SimpleNamespace(models={
        "Qwen2ForCausalLM": SimpleNamespace(
            module_name="vllm.model_executor.models.transformers",
            class_name="TransformersForCausalLM",
        ),
    })

    def register_model(name, target):
        registrations.append((name, target))
        module_name, class_name = target.split(":")
        registry.models[name] = SimpleNamespace(
            module_name=module_name, class_name=class_name,
        )

    registry.register_model = register_model
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.models",
                 "vllm.model_executor.models.registry", "vllm.envs"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    registry_module = sys.modules["vllm.model_executor.models.registry"]
    registry_module.ModelRegistry = registry
    envs = sys.modules["vllm.envs"]
    envs.environment_variables = {}
    sys.modules["vllm"].envs = envs
    source = (Path(__file__).resolve().parents[2]
              / "adapter_extension/src/hcu_vllm_das/qwq_activation.py")
    spec = importlib.util.spec_from_file_location(
        "hcu_vllm_das._qwq_activation_cpu_test", source,
    )
    owner = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, owner)
    spec.loader.exec_module(owner)
    point = SimpleNamespace(name="das_hcu_qwq_dense", load=lambda: owner.extension_spec)

    def activate():
        report, = activate_extensions(ExtensionContext("0.0.1", "0.33.0"), [point])
        assert report.status is ExtensionStatus.ACTIVE
        owner.check_health()

    return SimpleNamespace(
        owner=owner, registry=registry, registry_module=registry_module,
        envs=envs, registrations=registrations, activate=activate,
        error=ExtensionCommitError,
    )


def run_in_fork(callback):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires OS fork")
    context = multiprocessing.get_context("fork")
    reader, writer = context.Pipe(duplex=False)

    def child():
        reader.close()
        try:
            callback()
        except BaseException:
            writer.send(traceback.format_exc())
        else:
            writer.send(None)
        finally:
            writer.close()

    process = context.Process(target=child)
    process.start()
    writer.close()
    try:
        assert reader.poll(10), "forked extension activation did not finish"
        failure = reader.recv()
        process.join(5)
        assert failure is None, failure
        assert process.exitcode == 0
    finally:
        reader.close()
        if process.is_alive():
            process.terminate()
        process.join(5)


@pytest.mark.parametrize("master,nn,qwq,distill", [
    ("0", "1", False, False), ("1", "0", True, False), ("1", "1", True, True),
])
def test_qwen2_required_capabilities_follow_routes(activation, monkeypatch, master, nn, qwq, distill):
    from hcu_adapter.extensions import ExtensionContext, RequiredExtensionError, activate_extensions
    from hcu_vllm_das import distill_qwen_activation, qwen2_registry

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_USE_NN", nn)
    spec = importlib.util.spec_from_file_location(
        "hcu_vllm_das._distill_activation_cpu_test", distill_qwen_activation.__file__,
    )
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    points = [
        SimpleNamespace(name="das_hcu_qwq_dense", load=lambda: activation.owner.extension_spec),
        SimpleNamespace(name="das_hcu_distill_qwen", load=lambda: owner.extension_spec),
    ]
    for capability, enabled in (("qwq-dense-nn-silu", qwq), ("distill-qwen-nn", distill)):
        context = ExtensionContext("0.0.1", "0.33.0", requested_capabilities={capability})
        if enabled:
            reports = activate_extensions(context, points)
        else:
            with pytest.raises(RequiredExtensionError, match=capability) as error:
                activate_extensions(context, points)
            reports = error.value.reports
        assert any(capability in report.capabilities for report in reports) == enabled
    routes = qwen2_registry.routes()
    assert routes["qwq-32b"][2]() == qwq
    assert routes["deepseek-r1-distill-qwen-32b"][2]() == distill
    assert len(activation.registrations) == 1


def test_publication_is_idempotent_in_same_process(activation):
    activation.activate()
    publication = activation.owner._publication
    activation.activate()
    assert activation.owner._publication is publication
    assert len(activation.registrations) == 1
    assert activation.envs.environment_variables[activation.owner.FACTOR] is activation.owner.identity


@pytest.mark.parametrize("custom_ops", ["0", "1"])
def test_fork_reuses_owned_publication(activation, monkeypatch, custom_ops):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", custom_ops)
    activation.activate()
    publication = activation.owner._publication

    def child():
        activation.activate()
        activation.activate()
        assert activation.owner._publication is publication
        assert activation.registry.models["Qwen2ForCausalLM"] is publication[1]
        assert len(activation.registrations) == 1

    run_in_fork(child)
    activation.activate()
    assert len(activation.registrations) == 1


def test_fork_can_publish_when_parent_has_not_activated(activation):
    def child():
        activation.activate()
        assert len(activation.registrations) == 1

    run_in_fork(child)
    assert activation.owner._publication is None
    assert not activation.registrations
    activation.activate()
    assert len(activation.registrations) == 1


def test_fork_preserves_a_latched_activation_failure(activation):
    owner = activation.owner
    activation.envs.environment_variables[owner.FACTOR] = lambda: "foreign"
    with pytest.raises(activation.error):
        activation.activate()
    del activation.envs.environment_variables[owner.FACTOR]

    def child():
        with pytest.raises(activation.error):
            activation.activate()
        assert not activation.registrations

    run_in_fork(child)


@pytest.mark.parametrize("foreign", ["core-entry", "same-name-entry", "missing-entry",
                                    "factor", "missing-factor", "registry"])
def test_fork_rejects_publication_ownership_drift(activation, foreign):
    activation.activate()

    def child():
        owner = activation.owner
        if foreign == "core-entry":
            activation.registry.models["Qwen2ForCausalLM"] = SimpleNamespace(
                module_name="vllm.model_executor.models.transformers", class_name="TransformersForCausalLM",
            )
        elif foreign == "same-name-entry":
            activation.registry.models["Qwen2ForCausalLM"] = SimpleNamespace(
                module_name=owner.MODULE, class_name="HcuQwQForCausalLM",
            )
        elif foreign == "missing-entry":
            del activation.registry.models["Qwen2ForCausalLM"]
        elif foreign == "factor":
            activation.envs.environment_variables[owner.FACTOR] = lambda: "foreign"
        elif foreign == "missing-factor":
            del activation.envs.environment_variables[owner.FACTOR]
        else:
            activation.registry_module.ModelRegistry = SimpleNamespace(
                models=dict(activation.registry.models),
            )
        for attempt in range(2):
            with pytest.raises(activation.error):
                activation.activate()
        with pytest.raises(activation.error):
            owner.check_health()
        assert len(activation.registrations) == 1

    run_in_fork(child)
    activation.activate()


@pytest.mark.parametrize("foreign", ["registry", "same-name-entry", "factor", "own-getter"])
def test_first_activation_rejects_unowned_publication(activation, foreign):
    owner = activation.owner
    if foreign in ("registry", "same-name-entry"):
        activation.registry.models["Qwen2ForCausalLM"] = SimpleNamespace(
            module_name=owner.MODULE if foreign == "same-name-entry" else "foreign.module",
            class_name="HcuQwQForCausalLM",
        )
    else:
        activation.envs.environment_variables[owner.FACTOR] = (
            owner.identity if foreign == "own-getter" else lambda: "foreign"
        )
    with pytest.raises(activation.error):
        activation.activate()
    assert not activation.registrations
