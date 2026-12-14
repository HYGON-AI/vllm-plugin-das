# SPDX-License-Identifier: Apache-2.0
"""Compare the exact GEMM operands with the unmodified Torch/LightOp path."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
    ),
]


@pytest.mark.parametrize(
    "shape",
    [
        (1, 4304),
        (17, 4304),
        (256, 4304),
        (8192, 4304),
        (65536, 4304),
        (262144, 4304),
        (8192, 1, 4304),
        (262144, 1, 4304),
        (17, 3, 4304),
    ],
)
@pytest.mark.parametrize("magnitude", [1, 8])
def test_gelu_quant_preserves_int8_operand_and_scale_bitwise(shape, magnitude):
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    torch.manual_seed(20261210)
    x = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).float() * magnitude
    ).bfloat16()
    expected_q, expected_s = per_token_quant_int8(F.gelu(x, approximate="none"))
    actual_q, actual_s = gelu_quant_int8(x)
    assert torch.equal(expected_q, actual_q)
    assert torch.equal(expected_s, actual_s)
