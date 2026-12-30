# SPDX-License-Identifier: Apache-2.0
"""Check exact GELU GEMM operands, BF16 bias rounding and split layout."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
    ),
]


def _assert_operands(actual, expected):
    q, scale = actual
    expected_q, expected_scale = expected
    assert torch.equal(q, expected_q)
    # Compare NaN payloads as well when exercising every BF16 bit pattern.
    assert torch.equal(scale.view(torch.int32), expected_scale.view(torch.int32))


@torch.inference_mode()
def test_gfx936_gelu_mode_switch():
    from vllm_hcu.gfx936_fusions import aot

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    if reason := aot.unavailable_reason():
        pytest.skip(reason)
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.gfx936_fusions.model import Policy
    from vllm_hcu.gfx936_fusions.vision_kernels import gelu_quant

    aot.install()
    cfg = Policy("vision", None).config("gelu", 1344)
    torch.manual_seed(42)
    x = torch.randn(1344, 1, 4304, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(4304, device="cuda", dtype=x.dtype)
    x[0].fill_(2.078125)  # The two BF16 results also give different row scales.
    activation = torch.nn.GELU()
    for mode in ("tanh", "none", "tanh", "none"):
        activation.approximate = mode
        try:
            operands = gelu_quant(x, bias, activation, cfg)
        except aot.BinaryUnavailable:
            # A tanh lookup can populate the cache even on a binary miss.
            if mode == "tanh":
                continue
            raise
        _assert_operands(operands, per_token_quant_int8(activation(x + bias)))


def _check_gelu_quant(shape, magnitude, *, with_bias):
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    torch.manual_seed(20261210)
    x = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).float() * magnitude
    ).bfloat16()
    if with_bias:
        bias = torch.randn(4304, device="cuda", dtype=torch.bfloat16) * 0.1
        expected = per_token_quant_int8(F.gelu(x + bias, approximate="none"))
        actual = gelu_quant_int8(x, bias)
    else:
        expected = per_token_quant_int8(F.gelu(x, approximate="none"))
        actual = gelu_quant_int8(x)
    _assert_operands(actual, expected)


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
    _check_gelu_quant(shape, magnitude, with_bias=False)


@pytest.mark.parametrize(
    "shape", [(1, 4304), (17, 4304), (8192, 4304), (65536, 4304), (262144, 1, 4304)]
)
@pytest.mark.parametrize("magnitude", [0.1, 1, 8])
def test_bias_gelu_quant_operands_bitwise(shape, magnitude):
    _check_gelu_quant(shape, magnitude, with_bias=True)


@pytest.mark.parametrize("split", [False, True])
def test_bias_quant_graph(monkeypatch, split):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1" if split else "0")
    x = torch.randn(8192, 1, 4304, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(4304, dtype=torch.bfloat16, device="cuda")
    gelu_quant_int8(x, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gelu_quant_int8(x, bias)
    if split:
        x.normal_()
    graph.replay()
    if split:
        monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
        expected = gelu_quant_int8(x, bias)
    else:
        from lightop.quant import per_token_quant_int8

        expected = per_token_quant_int8(F.gelu(x + bias))
    torch.cuda.synchronize()
    _assert_operands(captured, expected)


def _check_split_layout(monkeypatch, x):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    bias = torch.zeros(4304, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
    expected = gelu_quant_int8(x, bias)
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1")
    _assert_operands(gelu_quant_int8(x, bias), expected)


@pytest.mark.parametrize("rows", [1, 17, 8192])
@pytest.mark.parametrize("peak_column", [4095, 4096, 4303])
def test_split_tail_participates_in_quantization_max(monkeypatch, rows, peak_column):
    x = torch.zeros(rows, 4304, dtype=torch.bfloat16, device="cuda")
    x[:, peak_column] = 80
    _check_split_layout(monkeypatch, x)


def test_all_bf16_bit_patterns_match_original_layout(monkeypatch):
    bits = torch.arange(17 * 4304, device="cuda", dtype=torch.int32).to(torch.int16)
    _check_split_layout(monkeypatch, bits.view(torch.bfloat16).reshape(17, 4304))
