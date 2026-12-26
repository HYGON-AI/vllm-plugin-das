# SPDX-License-Identifier: Apache-2.0
"""Packed channel INT4 is expanded once without rescaling or requantization."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import channel_w4a8 as provider


def test_signed_codes_and_expert_order():
    # Low nibble first, CT unsigned storage offset 8, including both extremes.
    packed = torch.tensor([[[0x76543210, -0x01234568]], [[-1, 0]]], dtype=torch.int32)
    expected = torch.tensor(
        [[list(range(-8, 8))], [[7] * 8 + [-8] * 8]], dtype=torch.int8,
    )
    assert torch.equal(provider.expand_codes(packed), expected)
    with pytest.raises(ValueError):
        provider.expand_codes(packed.float())


@pytest.mark.parametrize("kind,bits", [("int", 8), ("float", 8), ("float", 4)])
def test_other_formats_remain_upstream(monkeypatch, kind, bits):
    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    group = {
        "weights": {"type": kind, "num_bits": bits, "strategy": "channel"},
        "input_activations": {"type": "int", "num_bits": 8, "strategy": "token", "dynamic": True},
    }
    cfg = {"quant_method": "compressed-tensors", "format": "pack-quantized",
           "config_groups": {"experts": group}}
    override = provider.ChannelW4A8Config.override_quantization_method
    assert override(cfg, None, SimpleNamespace()) is None
    group["weights"].update(type="int", num_bits=4)
    assert override(cfg, "awq", SimpleNamespace()) is None
    for model in ("hy_v4", "deepseek_v41"):
        assert override(cfg, None, SimpleNamespace(model_type=model)) is None
