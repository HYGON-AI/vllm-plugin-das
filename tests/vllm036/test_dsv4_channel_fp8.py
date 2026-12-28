"""CPU configuration routing, not V4 GPU execution qualification."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das.quantization import dsv4_channel_fp8 as candidate
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)


@pytest.mark.parametrize("operation", ["kernel_reload", "checkpoint_reload", "weight_transfer"])
def test_auto_rejects_weight_updates_before_mutation(operation):
    from hcu_adapter.bridges.vllm_model_load import validate_model_weight_update
    from hcu_vllm_das.quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod

    layer = torch.nn.Linear(2, 2)
    method = object.__new__(HcuDSV41ChannelFP8MoEMethod)
    method._backend_mode = "auto"
    layer.quant_method = method
    original = layer.weight
    values = original.detach().clone()
    with pytest.raises(RuntimeError, match="both HT and LL"):
        validate_model_weight_update(layer, operation=operation)
    assert layer.weight is original and torch.equal(original, values)
    method._backend_mode = "ht"
    validate_model_weight_update(layer, operation=operation)


@pytest.mark.parametrize("missing", ["validator", "config", "worker"])
def test_auto_requires_worker_preflight_before_packing(monkeypatch, missing):
    from hcu_adapter.bridges import vllm_model_load
    from hcu_adapter.model_load import ModelMutationError
    from vllm import config
    from hcu_vllm_das.moe import deepep_auto
    from hcu_vllm_das.quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod

    cfg = SimpleNamespace(parallel_config=SimpleNamespace(
        worker_cls="unsupported" if missing == "worker" else vllm_model_load.POST_MODEL_LOAD_WORKER,
        distributed_executor_backend="mp", enable_elastic_ep=False,
    ))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none",
                        lambda: None if missing == "config" else cfg)
    if missing == "validator":
        monkeypatch.delattr(vllm_model_load, "validate_model_weight_update")
    method = object.__new__(HcuDSV41ChannelFP8MoEMethod)
    method._backend_mode = "auto"
    method._packed = None
    with patch.object(deepep_auto, "build_auto_kernel") as build:
        error = ModelMutationError if missing == "worker" else RuntimeError
        reason = "Adapter load seam" if missing == "worker" else "weight update preflight"
        with pytest.raises(error, match=reason):
            method.process_weights_after_loading(None)
        build.assert_not_called()


@pytest.mark.parametrize("version", [None, "bad", "0.32.0", "0.34.0", "1!0.36.0"])
def test_activation_rejects_foreign_release_before_publication(monkeypatch, version):
    from hcu_vllm_das import dsv4_activation

    calls = []
    monkeypatch.setattr(dsv4_activation, "_publication", None)
    monkeypatch.setattr(dsv4_activation._lifecycle, "run_once", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="epoch-zero vLLM 0.36"):
        dsv4_activation.activate(SimpleNamespace(vllm_version=version))
    assert calls == []


@pytest.mark.parametrize("version", ["0.36.0", "0.36.1", "0.36.0rc1", "0.36.0.dev1", "0.36.0+dtk2610"])
def test_activation_accepts_epoch_zero_release_line(monkeypatch, version):
    from hcu_vllm_das import dsv4_activation
    from hcu_vllm_das.adapter_api import adapter_module

    calls = []
    monkeypatch.setattr(dsv4_activation, '_lifecycle',
                        adapter_module('runtime_lifecycle').ProcessLocalLifecycle(
                            runtime_action='dsv4-channel-fp8', error_type=RuntimeError))
    monkeypatch.setattr(dsv4_activation, "_publication", object())
    monkeypatch.setattr(dsv4_activation, "check_health", lambda: calls.append("health"))
    dsv4_activation.activate(SimpleNamespace(vllm_version=version))
    assert calls == ["health", "health"]
    dsv4_activation.activate(SimpleNamespace(vllm_version=version))
    assert calls == ["health", "health", "health"]


def schema():
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": {
            "targets": ["Linear"],
            "weights": {"type": "float", "num_bits": 8, "strategy": "channel",
                        "symmetric": True, "dynamic": False},
            "input_activations": {"type": "float", "num_bits": 8,
                                  "strategy": "token", "symmetric": True,
                                  "dynamic": True},
        }},
        "ignore": ["re:.*attn.wo_a.*"],
    }


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v4_dspark"])
@pytest.mark.parametrize("user_quant", [None, "compressed-tensors", candidate.NAME])
def test_selects_only_owned_hcu_channel_schema(monkeypatch, model_type, user_quant):
    monkeypatch.setattr(candidate, "_is_hcu", lambda: True)
    value = schema()
    before = deepcopy(value)
    assert candidate.HcuDSV4ChannelFP8Config.override_quantization_method(
        value, user_quant, SimpleNamespace(model_type=model_type)
    ) == candidate.NAME
    assert value == before


@pytest.mark.parametrize("change", ["model", "platform", "backend", "integer", "block", "activation", "output"])
def test_foreign_schemas_keep_core_selection(monkeypatch, change):
    value = schema()
    model_type, user_quant = "deepseek_v4", None
    monkeypatch.setattr(candidate, "_is_hcu", lambda: change != "platform")
    group = value["config_groups"]["group_0"]
    if change == "model":
        model_type = "deepseek_v41"
    elif change == "backend":
        user_quant = "fp8"
    elif change == "integer":
        group["weights"]["type"] = "int"
    elif change == "block":
        group["weights"]["block_structure"] = [128, 128]
    elif change == "activation":
        group["input_activations"]["strategy"] = "tensor"
    elif change == "output":
        group["output_activations"] = group["input_activations"]
    assert candidate.HcuDSV4ChannelFP8Config.override_quantization_method(
        value, user_quant, SimpleNamespace(model_type=model_type)
    ) is None


def test_real_ct_schemes_reach_owned_experts_without_mutating_input(monkeypatch):
    value = schema()
    before = deepcopy(value)
    config = candidate.HcuDSV4ChannelFP8Config.from_config(value)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = SimpleNamespace(moe_backend="deep_gemm", num_logical_experts=8)
    layer.ckpt_gate_proj_name = "w1"
    layer.ckpt_up_proj_name = "w3"
    layer.ckpt_down_proj_name = "w2"
    owner = "hcu_vllm_das.quantization.channel_fp8_moe.create_channel_fp8_moe_method"
    sentinel = object()
    with patch(owner, return_value=sentinel) as factory:
        assert config.get_quant_method(layer, "layers.0.ffn.experts") is sentinel
    weights, inputs, moe, prefix = factory.call_args.args
    assert weights.strategy == "channel" and inputs.strategy == "token"
    assert moe is layer.moe_config
    assert prefix == "layers.0.ffn.experts"
    assert value == before


def test_non_deepgemm_experts_keep_core_method(monkeypatch):
    config = candidate.HcuDSV4ChannelFP8Config.from_config(schema())
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = SimpleNamespace(moe_backend="aiter")
    sentinel = object()
    with patch.object(CompressedTensorsConfig, "get_quant_method", return_value=sentinel):
        assert config.get_quant_method(layer, "layers.0.ffn.experts") is sentinel


def test_core_dspark_intermediate_mtp_config_retains_selected_quantization(monkeypatch):
    from vllm.config.model import ModelConfig
    from vllm.model_executor.layers import quantization

    monkeypatch.setattr(candidate, "_is_hcu", lambda: True)
    monkeypatch.setattr(quantization, "QUANTIZATION_METHODS", list(quantization.QUANTIZATION_METHODS))
    monkeypatch.setattr(quantization, "_CUSTOMIZED_METHOD_TO_QUANT_CONFIG",
                        dict(quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG))
    quantization.register_quantization_config(candidate.NAME)(candidate.HcuDSV4ChannelFP8Config)
    model = SimpleNamespace(
        quantization=candidate.NAME, allow_deprecated_quantization=False,
        hf_config=SimpleNamespace(model_type="deepseek_mtp", architectures=["DeepSeekV4MTPModel"]),
        model_arch_config=SimpleNamespace(quantization_config=schema()),
        quantization_config=None,
    )
    from vllm.config import model as model_owner

    monkeypatch.setattr(model_owner, "me_quant", quantization)
    platform = SimpleNamespace(verify_quantization=lambda name: None)
    monkeypatch.setattr(model_owner, "current_platform", platform)
    ModelConfig._verify_quantization(model)
    assert model.quantization == candidate.NAME
    assert candidate.HcuDSV4ChannelFP8Config.override_quantization_method(
        schema(), candidate.NAME,
        SimpleNamespace(model_type="deepseek_mtp", architectures=["DeepSeekMTPModel"]),
    ) is None
