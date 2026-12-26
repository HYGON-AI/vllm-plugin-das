# SPDX-License-Identifier: Apache-2.0
"""Compare fused HY4 gated INT8 output against the separate HCU operations."""

import pytest
import torch


@pytest.mark.parametrize("rows", [1, 384])
def test_elementwise_gate_quantization_matches_existing_int8_consumer(rows):
    if (torch.version.hip is None or not torch.cuda.is_available()
            or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938")):
        pytest.skip("requires gfx938")
    from hcu_vllm_das.models.hy4_standard.gated_output import quantize_gated_output

    lightop = pytest.importorskip("lightop.quant")
    torch.manual_seed(34)
    attention = torch.randn((rows, 16384), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(attention) * 2
    if rows > 1:
        attention[0].zero_()
        gate[1].fill_(float("-inf"))
    expected, scales = lightop.per_token_quant_int8(attention * gate.sigmoid())

    actual = quantize_gated_output(attention, gate)

    assert actual is not None
    assert torch.equal(actual.data, expected)
    assert torch.equal(actual.scale, scales)
    assert quantize_gated_output(attention[:, ::2], gate[:, ::2]) is None
