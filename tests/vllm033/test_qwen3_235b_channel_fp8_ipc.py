# SPDX-License-Identifier: Apache-2.0
"""Admission tests for the Qwen3-235B TP4 channel-FP8 route."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization.qwen3_channel_fp8 import Qwen3ChannelFp8Config
from hcu_vllm_das.quantization import qwen3_235b_channel_fp8 as target


def _moe():
    return SimpleNamespace(
        moe_backend="aiter", in_dtype=torch.bfloat16,
        activation=target.MoEActivation.SILU, is_act_and_mul=True,
        has_bias=False, is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(
            tp_size=4, dp_size=1, pcp_size=1, sp_size=1,
            use_ep=False, enable_eplb=False,
        ),
        num_logical_experts=128, experts_per_token=8,
        hidden_dim=4096, intermediate_size_per_partition=384,
    )


def test_qwen3_moe_explicit_quantization_admission():
    config = SimpleNamespace(
        model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"]
    )
    scheme = {"quant_method": "compressed-tensors", "format": "float-quantized"}
    name = Qwen3ChannelFp8Config.get_name()
    assert Qwen3ChannelFp8Config.override_quantization_method(
        scheme, name, hf_config=config
    ) == name
    assert Qwen3ChannelFp8Config.override_quantization_method(
        scheme, None, hf_config=config
    ) is None


@pytest.mark.parametrize("field,value", [
    ("tp_size", 2), ("use_ep", True), ("dp_size", 2),
])
def test_incompatible_parallelism_is_rejected(field, value):
    moe = _moe()
    setattr(moe.moe_parallel_config, field, value)
    with pytest.raises(ValueError, match="TP4"):
        target.Qwen3235BChannelFp8Method(None, None, moe)


def test_exact_geometry_is_admitted(monkeypatch):
    monkeypatch.setattr(target.CompressedTensorsMoEMethod, "__init__", lambda self, moe: None)
    monkeypatch.setattr(
        target, "adapter_module",
        lambda name: SimpleNamespace(op_disabled=lambda op: False),
    )
    method = target.Qwen3235BChannelFp8Method(None, None, _moe())
    assert method.experts_cls is target.Qwen3235BChannelFp8Experts
    assert target.PROBLEM.n1 == 768 and target.PROBLEM.k == 4096
