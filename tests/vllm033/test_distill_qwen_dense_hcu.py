"""Native numerical and changed-input Graph gates for the admitted dense path."""

import math
import os
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.distill_qwen_dense import DistillNNLinearMethod


pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires prepared HCU"),
]


def capture(callable):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            callable()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = callable()
    return graph, output


@pytest.mark.parametrize("output_width,input_width", [
    (7168, 5120), (5120, 5120), (55296, 5120), (5120, 27648), (152064, 5120),
])
@pytest.mark.parametrize("with_bias", [False, True])
@torch.inference_mode()
def test_nn_actual_projection_shapes_match_fp32_and_changed_input_graph(
    output_width, input_width, with_bias,
):
    torch.cuda.set_device(0)
    torch.manual_seed(42)
    original = torch.randn(output_width, input_width, device="cuda", dtype=torch.bfloat16)
    original.mul_(1 / math.sqrt(input_width))
    layer = SimpleNamespace(weight=torch.nn.Parameter(original.clone(), requires_grad=False))
    method = DistillNNLinearMethod()
    method.process_weights_after_loading(layer)
    inputs = torch.randn(8, input_width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(output_width, device="cuda", dtype=torch.bfloat16) if with_bias else None
    reference_weight = original.float()
    reference_bias = bias.float() if bias is not None else None
    graph, output = capture(lambda: method.apply(layer, inputs, bias))
    for _ in range(3):
        inputs.normal_()
        graph.replay()
        expected = torch.nn.functional.linear(inputs.float(), reference_weight, reference_bias)
        torch.testing.assert_close(output.float(), expected, rtol=0.02, atol=0.03125)
