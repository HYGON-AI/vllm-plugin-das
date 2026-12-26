# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5-VL CT IPC admission and tensor restoration."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import qwen25_vl_channel_int8 as provider
from hcu_vllm_das.quantization.channel_int8_ipc_moe import is_channel_int8
from compressed_tensors.quantization import QuantizationArgs


def test_admission_is_scoped_to_qwen25_vl():
    cfg = provider.Qwen25VLChannelInt8Config
    hf = SimpleNamespace(model_type="qwen2_5_vl", architectures=["Qwen2_5_VLForConditionalGeneration"])
    quant = dict(quant_method="compressed-tensors", format="int-quantized", kv_cache_scheme=None)
    assert cfg.override_quantization_method(quant, provider.QUANTIZATION, hf_config=hf) == provider.QUANTIZATION
    assert cfg.override_quantization_method(quant, None, hf_config=hf) is None
    for changed in (
        dict(quant, format="float-quantized"),
        dict(quant, kv_cache_scheme={"type": "float"}),
    ):
        with pytest.raises(ValueError):
            cfg.override_quantization_method(changed, provider.QUANTIZATION, hf_config=hf)
    hf.architectures = ["Qwen3ForCausalLM"]
    with pytest.raises(ValueError):
        cfg.override_quantization_method(quant, provider.QUANTIZATION, hf_config=hf)


def test_channel_scheme_requires_dynamic_symmetric_token_activation():
    scheme = dict(
        format="int-quantized",
        weights=QuantizationArgs(num_bits=8, type="int", strategy="channel", dynamic=False, symmetric=True),
        input_activations=QuantizationArgs(num_bits=8, type="int", strategy="token", dynamic=True, symmetric=True),
        output_activations=None,
    )
    assert is_channel_int8(scheme)
    scheme["input_activations"] = QuantizationArgs(
        num_bits=8, type="int", strategy="token", dynamic=True, symmetric=False,
    )
    assert not is_channel_int8(scheme)


def test_preprocessed_linear_retains_weight_and_rejects_wrong_stride(monkeypatch):
    from hcu_vllm_das import slimquant

    weight = torch.empty((6, 4), dtype=torch.int8).t()
    layer = SimpleNamespace(weight=weight, weight_scale=torch.ones((6, 1)))
    method = provider.Qwen3ChannelInt8LinearMethod(None)
    method._raw_weight_shape = (6, 4)
    method.supports_pre_processed_weights = True
    monkeypatch.setattr(slimquant, "is_weights_pre_processed", lambda: True)
    method.process_weights_after_loading(layer)
    assert layer.weight is weight
    layer.weight = weight.contiguous()
    with pytest.raises(RuntimeError, match="preprocessed INT8 linear layout"):
        method.process_weights_after_loading(layer)
