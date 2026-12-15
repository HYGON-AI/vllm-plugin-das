# SPDX-License-Identifier: Apache-2.0
"""Preserve Core dispatch outside the local, unquantized Qwen4 output layer."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("rows", [1, 32, 63, 64, 128, 513])
def test_cpu_and_unsupported_layouts_keep_default(monkeypatch, rows):
    from hcu_vllm_das.qwen4 import w4a8_head as head

    marker = object()
    monkeypatch.setattr(head.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(head.UnquantizedEmbeddingMethod, "apply",
                        lambda self, layer, x, bias: (marker, bias))
    layer = SimpleNamespace(weight=torch.empty(8, 2048))
    x = torch.empty(rows, 2048)
    bias = torch.empty(8)
    with torch.inference_mode():
        for b in (None, bias):
            assert head._GroupedHead().apply(layer, x, b) == (marker, b)


def test_non_ct_head_is_untouched():
    from hcu_vllm_das.qwen4.w4a8_head import configure_head

    head = SimpleNamespace(quant_method=object())
    original = head.quant_method
    configure_head(SimpleNamespace(lm_head=head), SimpleNamespace(quant_config=None))
    assert head.quant_method is original


@pytest.mark.parametrize("experts", [(), (False,), (True, False), (True, True)])
def test_only_packed_target_experts_enable_grouped_head(monkeypatch, experts):
    from hcu_vllm_das.qwen4 import w4a8_head as head
    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe

    # A draft-only rule also creates a packed config. Only the methods
    # actually installed on the target runners should qualify the head.
    monkeypatch.setattr(w4a8_moe.current_platform, "device_name", "hcu")
    scheme = dict(
        weights=SimpleNamespace(num_bits=4, type="int", strategy="channel",
                                symmetric=True, dynamic=False, group_size=-1),
        input_activations=SimpleNamespace(num_bits=8, type="int", strategy="token",
                                         symmetric=True, dynamic=True, group_size=None),
        format="pack-quantized",
    )
    targets = {"mtp.layers.0.fc": scheme}
    for i, packed in enumerate(experts):
        if packed:
            targets[f"model.layers.{i}.mlp.experts.0.gate_proj"] = scheme
    source = w4a8_moe.CompressedTensorsConfig(
        target_scheme_map=targets, ignore=[], quant_format="pack-quantized",
    )
    config = fp8_moe.local_config(SimpleNamespace(
        quant_config=source, kernel_config=SimpleNamespace(moe_backend="aiter"),
        model_config=SimpleNamespace(quantization="compressed-tensors"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
    ))
    assert isinstance(config.quant_config, w4a8_moe.Qwen4PackedConfig)
    lm_head = head.ParallelLMHead.__new__(head.ParallelLMHead)
    torch.nn.Module.__init__(lm_head)
    original = head.UnquantizedEmbeddingMethod()
    lm_head.quant_method = original
    layers = [
        SimpleNamespace(routed_experts=SimpleNamespace(
            quant_method=w4a8_moe.Qwen4PackedMethod(SimpleNamespace()) if packed else object(),
        ))
        for packed in experts
    ]
    model = SimpleNamespace(lm_head=lm_head, moe_layers=layers)
    head.configure_head(model, config)
    if experts and all(experts):
        assert isinstance(lm_head.quant_method, head._GroupedHead)
    else:
        assert lm_head.quant_method is original
