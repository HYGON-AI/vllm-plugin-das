# SPDX-License-Identifier: Apache-2.0
"""Check the Qwen4 CT selector without initializing any accelerator."""

from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.qwen4.w4a8_policy import packed_channel


def scheme():
    return dict(
        weights=NS(num_bits=4, type="int", strategy="channel", symmetric=True,
                   dynamic=False, group_size=-1),
        input_activations=NS(num_bits=8, type="int", strategy="token", symmetric=True,
                             dynamic=True, group_size=None),
        format="pack-quantized",
    )


def test_channel_int4_token_int8():
    entry = scheme()
    assert packed_channel(entry, None)
    entry["format"] = None
    assert packed_channel(entry, "pack-quantized")
    assert not packed_channel(entry, "int-quantized")
    assert not packed_channel(None, "pack-quantized")


@pytest.mark.parametrize(("key", "name", "value"), [
    ("weights", "num_bits", 8),
    ("weights", "type", "float"),
    ("weights", "strategy", "group"),
    ("weights", "group_size", 128),
    ("weights", "symmetric", False),
    ("weights", "actorder", "group"),
    ("input_activations", "dynamic", False),
    ("input_activations", "symmetric", False),
    ("input_activations", "type", "float"),
    ("input_activations", "group_size", 64),
])
def test_unrelated_schemes_are_not_claimed(key, name, value):
    entry = scheme()
    setattr(entry[key], name, value)
    assert not packed_channel(entry, "pack-quantized")


def test_draft_resolution_is_local_and_idempotent(monkeypatch):
    from vllm.models.qwen4_exp.amd import mtp

    from hcu_vllm_das.qwen4 import w4a8_moe, w4a8_policy

    source = NS(target_scheme_map={"projection": scheme()}, quant_format="pack-quantized")
    draft = NS(quant_config=source, kernel_config=NS(moe_backend="aiter"))
    calls = []

    def resolve(config, index):
        calls.append((config, index))
        return draft

    monkeypatch.setattr(mtp, "_make_draft_vllm_config", resolve, raising=False)
    monkeypatch.setattr(w4a8_moe, "packed_config", lambda c, s: (c, s))
    w4a8_policy.install_draft_config()
    w4a8_policy.install_draft_config()
    assert mtp._make_draft_vllm_config("target", 40) == (draft, source)
    draft.kernel_config.moe_backend = "auto"
    assert mtp._make_draft_vllm_config("target", 40) is draft
    draft.kernel_config.moe_backend = "aiter"
    draft.quant_config = None
    assert mtp._make_draft_vllm_config("target", 40) is draft
    assert calls == [("target", 40)] * 3


@pytest.mark.parametrize("prefix", ["model.layers.0.mlp.experts", "mtp.layers.40.mlp.experts"])
def test_real_ct_expert_dispatch_is_local(monkeypatch, prefix):
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe as packed

    monkeypatch.setattr(packed.current_platform, "device_name", "hcu")
    targets = {r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$": scheme()}
    source = packed.CompressedTensorsConfig(
        target_scheme_map=targets, ignore=[], quant_format="pack-quantized",
    )
    config = NS(kernel_config=NS(moe_backend="aiter"), quant_config=source,
                model_config=NS(quantization="compressed-tensors"),
                parallel_config=NS(pipeline_parallel_size=1))
    selected = fp8_moe.local_config(config)
    assert isinstance(selected.quant_config, packed.Qwen4PackedConfig)
    assert config.quant_config is source
    assert selected.quant_config.target_scheme_map is not targets
    layer = packed.RoutedExperts.__new__(packed.RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.moe_config = NS(
        moe_backend="aiter", in_dtype=torch.bfloat16, activation=MoEActivation.SILU,
        num_logical_experts=256, hidden_dim=2048, intermediate_size_per_partition=512,
        experts_per_token=8, has_bias=False, is_lora_enabled=False,
        moe_parallel_config=NS(tp_size=1, dp_size=1, pcp_size=1, sp_size=1,
                               use_ep=False, enable_eplb=False),
    )
    method = selected.quant_config.get_quant_method(layer, prefix)
    assert isinstance(method, packed.Qwen4PackedMethod)
    selected.quant_config.ignore.append(f"{prefix}.255.down_proj")
    with pytest.raises(ValueError, match="identical"):
        selected.quant_config.get_quant_method(layer, prefix)
    assert source.ignore == []
    config.kernel_config.moe_backend = "auto"
    assert fp8_moe.local_config(config) is config
