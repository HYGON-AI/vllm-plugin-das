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


@pytest.mark.parametrize("version", [None, "bad", "0.32.0", "0.34.0", "1!0.33.0"])
def test_activation_rejects_foreign_release_before_publication(monkeypatch, version):
    from hcu_vllm_das import dsv4_activation

    calls = []
    monkeypatch.setattr(dsv4_activation, "_publication", None)
    monkeypatch.setattr(dsv4_activation._lifecycle, "run_once", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="epoch-zero vLLM 0.33"):
        dsv4_activation.activate(SimpleNamespace(vllm_version=version))
    assert calls == []


@pytest.mark.parametrize("version", ["0.33.0", "0.33.1", "0.33.0rc1", "0.33.0.dev1", "0.33.0+dtk2610"])
def test_activation_accepts_epoch_zero_release_line(monkeypatch, version):
    from hcu_vllm_das import dsv4_activation

    calls = []
    monkeypatch.setattr(dsv4_activation, "_publication", object())
    monkeypatch.setattr(dsv4_activation, "check_health", lambda: calls.append("health"))
    dsv4_activation.activate(SimpleNamespace(vllm_version=version))
    assert calls == ["health"]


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


def dspark_config():
    from vllm.config import CUDAGraphMode

    return SimpleNamespace(
        quant_config=candidate.HcuDSV4ChannelFP8Config.from_config(schema()),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"), enforce_eager=False,
        ),
        speculative_config=SimpleNamespace(
            method="dspark", num_speculative_tokens=7,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v4", sample_from_anchor=True),
                enforce_eager=False,
            ),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            data_parallel_size=8, enable_expert_parallel=True,
            all2all_backend="deepep_auto", enable_eplb=False,
            enable_elastic_ep=False, enable_dbo=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[8, 64, 512],
        ),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm", monokernel=False),
        lora_config=None, use_v2_model_runner=True, additional_config={"retained": 1},
    )


def test_v4_draft_owns_private_transport_without_mutating_target():
    from hcu_vllm_das import dspark_agrs, dspark_graph

    config = dspark_config()
    original_parallel = config.parallel_config
    original_extra = config.additional_config
    assert dspark_graph.native_decode_dspark(config)
    draft = dspark_agrs.draft_config(config)
    assert draft is not config and draft.parallel_config is not original_parallel
    assert draft.parallel_config.all2all_backend == "allgather_reducescatter"
    assert original_parallel.all2all_backend == "deepep_auto"
    assert draft.additional_config is not original_extra
    assert original_extra == {"retained": 1}
    assert draft.additional_config["retained"] == 1
    assert draft.quant_config is config.quant_config
    assert dspark_agrs.is_owned_draft(draft)
    assert dspark_agrs.draft_config(draft) is draft
    assert dspark_graph.token_capacity(draft).query_rows == 8192


@pytest.mark.parametrize("field,value", [
    ("data_parallel_size", 4), ("tensor_parallel_size", 2),
    ("all2all_backend", "allgather_reducescatter"),
])
def test_v4_draft_rejects_unqualified_topologies(field, value):
    from hcu_vllm_das import dspark_agrs, dspark_graph

    config = dspark_config()
    setattr(config.parallel_config, field, value)
    assert not dspark_graph.native_decode_dspark(config)
    with pytest.raises(ValueError):
        dspark_agrs.draft_config(config)


def test_v4_draft_rejects_foreign_model_or_runner():
    from hcu_vllm_das import dspark_agrs, dspark_graph

    config = dspark_config()
    config.quant_config = object()
    assert not dspark_graph.native_decode_dspark(config)
    with pytest.raises(ValueError, match="quantization"):
        dspark_agrs.draft_config(config)
    config = dspark_config()
    config.speculative_config.draft_model_config.hf_config.model_type = "deepseek_v41"
    with pytest.raises(ValueError, match="matching native"):
        dspark_agrs.draft_config(config)
    config = dspark_config()
    config.use_v2_model_runner = False
    with pytest.raises(ValueError, match="V2"):
        dspark_agrs.draft_config(config)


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
