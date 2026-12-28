import pytest
import torch

from tests.fixtures.vision_rotary import require_rotary_kernel
from vllm_hcu.ops.vision_bias_rotary import vision_bias_rotary
from vllm_hcu.ops.vision_strided_rotary import _rotary_contiguous_output

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.fixture(scope="module", autouse=True)
def _require_reference_kernel():
    require_rotary_kernel()


@pytest.mark.parametrize("rows", [1, 7, 8192, 65536, 262144, 393216])
@pytest.mark.parametrize("tile8", [False, True])
def test_bf16_bias_rounding_and_both_outputs_bitwise(rows, tile8, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_ROPE_TILE8", "1" if tile8 else "0")
    qkv = torch.randn(rows, 1, 3456, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(3456, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(rows, 36, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    biased = qkv + bias
    expected_qk = _rotary_contiguous_output(biased, cos, sin)
    expected_v = biased.view(rows, 3, 16, 72)[:, 2].unsqueeze(0)
    actual_qk, actual_v = vision_bias_rotary(qkv, bias, cos, sin)
    assert torch.equal(actual_qk.view(torch.int16), expected_qk.view(torch.int16))
    assert torch.equal(actual_v.view(torch.int16), expected_v.view(torch.int16))
    assert actual_qk.is_contiguous() and actual_v.is_contiguous()


@pytest.mark.parametrize("tile8", [False, True])
def test_compiled_changed_input_graph(tile8, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_ROPE_TILE8", "1" if tile8 else "0")
    qkv = torch.randn(8192, 1, 3456, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(3456, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(8192, 36, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    for _ in range(3):
        vision_bias_rotary(qkv, bias, cos, sin)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = vision_bias_rotary(qkv, bias, cos, sin)
    qkv.normal_()
    bias.normal_()
    cos.normal_()
    sin.normal_()
    graph.replay()
    torch.cuda.synchronize()
    biased = qkv + bias
    expected = (
        _rotary_contiguous_output(biased, cos, sin),
        biased.view(8192, 3, 16, 72)[:, 2].unsqueeze(0),
    )
    assert all(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(captured, expected)
    )
    compiled = torch.compile(vision_bias_rotary, backend="eager", fullgraph=True)
    assert all(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(compiled(qkv, bias, cos, sin), expected)
    )
