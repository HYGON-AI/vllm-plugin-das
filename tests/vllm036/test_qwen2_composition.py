"""Exercise installed model entry points with the real Adapter lifecycle."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import tomllib

import pytest


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("model_name", [
    "Qwen2-unrelated", "DeepSeek-R1-Distill-Qwen-32B", "QwQ-32B",
])
def test_real_core_embedding_conversion_preserves_subclass_and_pooler(
    monkeypatch, tmp_path, model_name, disabled,
):
    import torch
    from hcu_vllm_das import qwen2_dispatch, qwen2_registry
    from vllm.config import PoolerConfig
    from vllm.config import vllm as config_module
    from vllm.model_executor.models.adapters import as_embedding_model
    from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM

    initialized = []

    def allocate(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.config = vllm_config.model_config
        initialized.append((type(self), prefix))

    monkeypatch.setattr(Qwen2ForCausalLM, "__init__", allocate)
    monkeypatch.setattr(qwen2_registry, "_routes", {})
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if disabled else "1")
    model_path = tmp_path / model_name
    model_path.mkdir()
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(model_path), revision=None, head_dtype=torch.float32,
            pooler_config=PoolerConfig(seq_pooling_type="LAST", tok_pooling_type="ALL"),
        ),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False, async_scheduling=False),
    )
    monkeypatch.setattr(config_module, "_current_vllm_config", config)
    reference_type = as_embedding_model(Qwen2ForCausalLM)
    reference = reference_type(vllm_config=config, prefix="reference")
    converted_type = as_embedding_model(qwen2_dispatch.HcuQwen2ForCausalLM)
    converted = converted_type(vllm_config=config, prefix="converted")
    assert type(converted) is converted_type
    assert type(converted.pooler) is type(reference.pooler)
    assert converted.pooler.get_supported_tasks() == reference.pooler.get_supported_tasks()
    assert converted.vllm_config is config
    assert initialized == [(reference_type, "reference"), (converted_type, "converted")]


@pytest.fixture
def composition(monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError, ExtensionContext, activate_extensions
    from hcu_vllm_das import qwen2_registry
    from hcu_vllm_das.adapter_api import adapter_module

    source = Path(__file__).resolve().parents[2] / "adapter_extension"
    package = source / "src/hcu_vllm_das"
    # These legacy ports are intentionally absent from production discovery.
    # Exercise their composition only through explicit test-local enrollment.
    entries = {
        "das_hcu_distill_qwen": "hcu_vllm_das.distill_qwen_activation:extension_spec",
        "das_hcu_qwq_dense": "hcu_vllm_das.qwq_activation:extension_spec",
    }
    names = set(entries)
    registrations = []
    registry = SimpleNamespace(models={"Qwen2ForCausalLM": SimpleNamespace(
        module_name="vllm.model_executor.models.transformers", class_name="TransformersForCausalLM",
    )})

    def register_model(name, target):
        registrations.append(target)
        module_name, class_name = target.split(":")
        registry.models[name] = SimpleNamespace(module_name=module_name, class_name=class_name)

    registry.register_model = register_model
    for name in ("vllm", "vllm.envs", "vllm.model_executor", "vllm.model_executor.models",
                 "vllm.model_executor.models.registry", "vllm.model_executor.models.transformers"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["vllm.model_executor.models.registry"].ModelRegistry = registry
    environment = sys.modules["vllm.envs"]
    environment.environment_variables = {}
    sys.modules["vllm"].envs = environment

    class CoreModel:
        def __init__(self, *, vllm_config, prefix=""):
            self.config = vllm_config
            self.prefix = prefix

    sys.modules["vllm.model_executor.models.transformers"].TransformersForCausalLM = CoreModel
    lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle
    monkeypatch.setattr(qwen2_registry, "_publication", None)
    monkeypatch.setattr(qwen2_registry, "_routes", {})
    monkeypatch.setattr(qwen2_registry, "_lifecycle", lifecycle(
        runtime_action="qwen2-model-registry", error_type=ExtensionCommitError,
    ))

    def load(name, filename):
        spec = importlib.util.spec_from_file_location("hcu_vllm_das." + name, package / filename)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    owners = []
    for name, value in entries.items():
        if name in names:
            module_name = value.split(":")[0].rsplit(".", 1)[-1]
            owners.append((name, load("_composition_" + module_name, module_name + ".py")))
    assert owners
    dispatcher = load("_composition_dispatch", "qwen2_dispatch.py").HcuQwen2ForCausalLM
    for flag in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_USE_NN"):
        monkeypatch.delenv(flag, raising=False)
    return SimpleNamespace(
        owners=owners, registry=registry, registrations=registrations, dispatcher=dispatcher,
        core=CoreModel, context=ExtensionContext("0.0.1", "0.33.0"), activate=activate_extensions,
        error=ExtensionCommitError, environment=environment,
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("disabled", [False, True])
def test_explicit_extensions_share_one_lazy_owner(composition, monkeypatch, reverse, disabled):
    from hcu_adapter.extensions import ExtensionStatus
    from hcu_vllm_das.qwen2_registry import routes

    if disabled:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    owners = composition.owners[::-1] if reverse else composition.owners
    for name, owner in owners:
        owner.extension_spec().activate(composition.context)
    points = [SimpleNamespace(name=name, load=lambda owner=owner: owner.extension_spec)
              for name, owner in owners]
    reports = composition.activate(composition.context, points)
    assert len(reports) == len(owners)
    assert all(report.status is ExtensionStatus.ACTIVE for report in reports)
    assert composition.registrations == ["hcu_vllm_das.qwen2_dispatch:HcuQwen2ForCausalLM"]
    for model_name, (module_name, class_name, enabled) in routes().items():
        class Candidate(composition.core):
            pass

        candidate = ModuleType(module_name)
        candidate.is_target = lambda config: config.model_config.valid
        setattr(candidate, class_name, Candidate)
        monkeypatch.setitem(sys.modules, module_name, candidate)
        config = SimpleNamespace(model_config=SimpleNamespace(
            model="/mnt/models/" + model_name, valid=True,
        ))
        actual = composition.dispatcher(vllm_config=config, prefix="target")
        assert type(actual) is (composition.core if disabled else Candidate)
        assert actual.prefix == "target"
        config.model_config.valid = False
        assert type(composition.dispatcher(vllm_config=config)) is composition.core
    unrelated = SimpleNamespace(model_config=SimpleNamespace(model="/mnt/qwq-experiments/Other-Qwen2"))
    assert type(composition.dispatcher(vllm_config=unrelated)) is composition.core
    for name, owner in owners:
        owner.check_health()


def test_shared_router_rejects_foreign_owner_without_overwriting(composition):
    foreign = SimpleNamespace(module_name="foreign", class_name="ForeignModel")
    composition.registry.models["Qwen2ForCausalLM"] = foreign
    for name, owner in composition.owners:
        with pytest.raises(composition.error, match="foreign Qwen2"):
            owner.extension_spec().activate(composition.context)
    assert composition.registry.models["Qwen2ForCausalLM"] is foreign
    assert not composition.registrations


def test_each_compile_policy_is_checked_after_publication(composition, monkeypatch):
    for name, owner in composition.owners:
        owner.extension_spec().activate(composition.context)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    for name, owner in composition.owners:
        with pytest.raises(composition.error):
            owner.check_health()


def test_v036_discovery_preserves_upstream_qwen2():
    from vllm.model_executor.models.registry import ModelRegistry

    source = Path(__file__).resolve().parents[2] / "adapter_extension"
    entries = tomllib.loads((source / "pyproject.toml").read_text())["project"]["entry-points"]["hcu_adapter.extensions"]
    assert not {"das_hcu_distill_qwen", "das_hcu_qwq_dense"}.intersection(entries)
    entry = ModelRegistry.models["Qwen2ForCausalLM"]
    assert entry.module_name == "vllm.model_executor.models.transformers"
    assert entry.class_name == "TransformersForCausalLM"


def test_default_qwen2_owner_matches_installed_core():
    """Reject a stale test fixture if a new Core relocates Qwen2 again."""
    from vllm.model_executor.models.registry import ModelRegistry

    entry = ModelRegistry.models['Qwen2ForCausalLM']
    assert (entry.module_name, entry.class_name) == (
        'vllm.model_executor.models.transformers', 'TransformersForCausalLM',
    )
