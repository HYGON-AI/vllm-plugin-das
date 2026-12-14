import pytest
import torch
from vllm_hcu.ops.vision_bias_residual import vision_bias_residual

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.mark.parametrize("rows", [0, 1, 1024, 65536, 262144, 1048576])
@pytest.mark.parametrize("rank", [2, 3])
def test_native_two_add_outputs_bitwise_equal(rows, rank):
    shape = (rows, 1152) if rank == 2 else (rows, 1, 1152)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    bias = torch.randn(1152, device="cuda", dtype=torch.bfloat16)
    expected = residual + (x + bias)
    actual = vision_bias_residual(x, bias, residual)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_retains_both_roundings_and_graph_changed_inputs():
    x = torch.ones(1024, 1, 1152, device="cuda", dtype=torch.bfloat16)
    bias = torch.full((1152,), 0.00390625, device="cuda", dtype=torch.bfloat16)
    residual = torch.full_like(x, -0.00390625)
    for _ in range(3):
        vision_bias_residual(x, bias, residual)
    expected = residual + (x + bias)
    one_round = (residual.float() + x.float() + bias.float()).bfloat16()
    assert not torch.equal(expected, one_round)
    actual = vision_bias_residual(x, bias, residual)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = vision_bias_residual(x, bias, residual)
    x.normal_()
    residual.normal_()
    bias.normal_()
    graph.replay()
    torch.cuda.synchronize()
    expected = residual + (x + bias)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))
    compiled = torch.compile(vision_bias_residual, backend="eager", fullgraph=True)
    assert torch.equal(
        compiled(x, bias, residual).view(torch.int16), expected.view(torch.int16)
    )
