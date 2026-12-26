"""CPU loader/layout and policy contracts; device acceptance is separate."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.distill_qwen_dense import DistillNNLinearMethod, is_target
from hcu_vllm_das.environment import distill_qwen_nn_enabled
from vllm.model_executor.parameter import ModelWeightParameter


@pytest.fixture(autouse=True)
def single_rank_parameter_context(monkeypatch):
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)


@pytest.mark.parametrize("shape", [(24, 16), (32, 16), (16, 32)])
@pytest.mark.parametrize("batch_shape", [(3,), (2, 3)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_official_parameter_axes_values_and_reload_survive_nn_packing(
    shape, batch_shape, with_bias
):
    generator = torch.Generator().manual_seed(42)
    checkpoint = torch.randn(*shape, dtype=torch.bfloat16, generator=generator)
    weight = ModelWeightParameter(
        data=checkpoint.clone(), input_dim=1, output_dim=0,
        weight_loader=lambda parameter, loaded: parameter.data.copy_(loaded),
    )
    layer = SimpleNamespace(weight=weight)
    method = DistillNNLinearMethod()
    method.process_weights_after_loading(layer)
    assert layer.weight is weight
    assert (weight.input_dim, weight.output_dim) == (1, 0)
    assert weight.stride() == (1, shape[0])
    inputs = torch.randn(*batch_shape, shape[1], dtype=torch.bfloat16, generator=generator)
    bias = torch.randn(shape[0], dtype=torch.bfloat16, generator=generator) if with_bias else None
    actual = method.apply(layer, inputs, bias)
    expected = torch.nn.functional.linear(inputs, checkpoint, bias)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.03125)
    replacement = torch.randn(*shape, dtype=torch.bfloat16, generator=generator)
    weight.weight_loader(weight, replacement)
    method.process_weights_after_loading(layer)
    assert layer.weight is weight
    torch.testing.assert_close(weight, replacement, rtol=0, atol=0)


def target_config():
    return SimpleNamespace(model_config=SimpleNamespace(
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        hf_config=SimpleNamespace(
            architectures=["Qwen2ForCausalLM"], model_type="qwen2",
            hidden_size=5120, intermediate_size=27648, num_hidden_layers=64,
            num_attention_heads=40, num_key_value_heads=8, hidden_act="silu",
        ),
    ))


def test_target_does_not_admit_other_qwen_or_deepseek_models():
    config = target_config()
    assert is_target(config)
    for name in ("QwQ-32B", "DeepSeek-R1", "Qwen2.5-32B-Instruct"):
        config.model_config.model = name
        assert not is_target(config)
    config = target_config()
    config.model_config.hf_config.num_key_value_heads = 40
    assert not is_target(config)


@pytest.mark.parametrize("name", [
    "VLLM_HCU_USE_CUSTOM_OPS", "VLLM_USE_NN",
])
def test_existing_legacy_switches_have_independent_rollback(monkeypatch, name):
    for flag in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_USE_NN"):
        monkeypatch.delenv(flag, raising=False)
    assert distill_qwen_nn_enabled()
    monkeypatch.setenv(name, "0")
    assert not distill_qwen_nn_enabled()


@pytest.mark.parametrize("model_name,enabled", [
    ("DeepSeek-R1-Distill-Qwen-32B", True), ("QwQ-32B", False),
])
def test_composition_changes_only_target_linear_method(monkeypatch, model_name, enabled):
    from hcu_vllm_das import distill_qwen_dense
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm

    original = {}

    def initialize(model, *, vllm_config, prefix):
        torch.nn.Module.__init__(model)
        model.projection = distill_qwen_dense.LinearBase.__new__(distill_qwen_dense.LinearBase)
        torch.nn.Module.__init__(model.projection)
        model.projection.quant_method = distill_qwen_dense.UnquantizedLinearMethod()
        model.act_fn = SiluAndMul(compile_native=False)
        model.norm = RMSNorm(16)
        original.update(activation=model.act_fn, norm=model.norm,
                        method=model.projection.quant_method)

    monkeypatch.setattr(distill_qwen_dense.Qwen2ForCausalLM, "__init__", initialize)
    monkeypatch.setattr(distill_qwen_dense.envs, "VLLM_BATCH_INVARIANT", False)
    for flag in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_USE_NN"):
        monkeypatch.delenv(flag, raising=False)
    config = target_config()
    config.model_config.model = model_name
    config.model_config.dtype = torch.bfloat16
    config.quant_config = None
    config.lora_config = None
    with set_current_vllm_config(VllmConfig()):
        model = distill_qwen_dense.HcuDistillQwenForCausalLM(vllm_config=config)
    assert model.act_fn is original["activation"]
    assert model.norm is original["norm"]
    assert type(model.act_fn) is SiluAndMul
    assert type(model.norm) is RMSNorm
    if enabled:
        assert type(model.projection.quant_method) is DistillNNLinearMethod
        assert model.projection.quant_method is not original["method"]
    else:
        assert model.projection.quant_method is original["method"]


@pytest.fixture
def publication_context(monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError
    from hcu_vllm_das import distill_qwen_activation as activation
    from hcu_vllm_das import qwen2_registry
    from hcu_vllm_das.adapter_api import adapter_module
    from vllm import envs
    from vllm.model_executor.models.registry import ModelRegistry

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    envs.environment_variables.pop(activation._FACTOR, None)
    monkeypatch.setattr(activation, "_publication", None)
    monkeypatch.setattr(qwen2_registry, "_publication", None)
    monkeypatch.setattr(qwen2_registry, "_routes", {})
    monkeypatch.setattr(qwen2_registry, "_lifecycle", adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
        runtime_action="qwen2-model-registry", error_type=ExtensionCommitError,
    ))
    monkeypatch.setattr(activation, "_lifecycle", adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
        runtime_action="distill-qwen-dense", error_type=ExtensionCommitError,
    ))
    for flag in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_USE_NN", "VLLM_HCU_USE_CUSTOM_SILU_AND_MUL"):
        monkeypatch.delenv(flag, raising=False)
    return activation, ModelRegistry, envs


def test_lazy_publication_is_idempotent_and_policy_is_cache_bound(publication_context, monkeypatch):
    activation, registry, envs = publication_context
    context = SimpleNamespace(vllm_version="0.33.0")
    activation.activate(context)
    entry = registry.models["Qwen2ForCausalLM"]
    assert entry.module_name == "hcu_vllm_das.qwen2_dispatch"
    assert entry.class_name == "HcuQwen2ForCausalLM"
    assert envs.environment_variables[activation._FACTOR]() == activation.identity()
    activation.activate(context)
    assert registry.models["Qwen2ForCausalLM"] is entry
    monkeypatch.setenv("VLLM_USE_NN", "0")
    from hcu_adapter.extensions import ExtensionCommitError
    with pytest.raises(ExtensionCommitError, match="policy changed"):
        activation.check_health()


def test_foreign_owner_is_not_overwritten_and_failure_latches(publication_context):
    activation, registry, envs = publication_context
    foreign = SimpleNamespace(module_name="another_plugin", class_name="ForeignModel")
    registry.models["Qwen2ForCausalLM"] = foreign
    from hcu_adapter.extensions import ExtensionCommitError
    with pytest.raises(ExtensionCommitError, match="foreign Qwen2"):
        activation.activate(SimpleNamespace(vllm_version="0.33.0"))
    assert registry.models["Qwen2ForCausalLM"] is foreign
    assert activation._FACTOR not in envs.environment_variables
    with pytest.raises(ExtensionCommitError, match="foreign Qwen2"):
        activation.check_health()


def test_late_registry_change_is_refused(publication_context):
    activation, registry, _ = publication_context
    activation.activate(SimpleNamespace(vllm_version="0.33.0"))
    registry.models["Qwen2ForCausalLM"] = object()
    from hcu_adapter.extensions import ExtensionCommitError
    with pytest.raises(ExtensionCommitError, match="owner or compile policy changed"):
        activation.check_health()
