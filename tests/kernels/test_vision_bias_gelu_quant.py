# SPDX-License-Identifier: Apache-2.0
"""Preserve BF16 bias-add and GELU rounding before original INT8 quantization."""

import pytest
import torch
from torch.nn import functional as F

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
    ),
]


@pytest.mark.parametrize(
    "shape", [(1, 4304), (17, 4304), (8192, 4304), (65536, 4304), (262144, 1, 4304)]
)
@pytest.mark.parametrize("magnitude", [0.1, 1, 8])
def test_bias_gelu_quant_operands_bitwise(shape, magnitude):
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    torch.manual_seed(20261210)
    x = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).float() * magnitude
    ).bfloat16()
    bias = torch.randn(4304, device="cuda", dtype=torch.bfloat16) * 0.1
    reference_q, reference_s = per_token_quant_int8(
        F.gelu(x + bias, approximate="none")
    )
    q, s = gelu_quant_int8(x, bias)
    assert torch.equal(q, reference_q)
    assert torch.equal(s, reference_s)


def test_bias_quant_graph():
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    x = torch.randn((8192, 1, 4304), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(4304, device="cuda", dtype=torch.bfloat16)
    gelu_quant_int8(x, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = gelu_quant_int8(x, bias)
    graph.replay()
    reference_q, reference_s = per_token_quant_int8(F.gelu(x + bias))
    assert torch.equal(q, reference_q) and torch.equal(s, reference_s)
