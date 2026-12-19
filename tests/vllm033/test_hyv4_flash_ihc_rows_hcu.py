# SPDX-License-Identifier: Apache-2.0
"""Compare both iHC outputs with Core after changing inputs on graph replay."""
import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("tokens", [96, 97, 240, 768, 1025, 4097, 8192])
@torch.inference_mode()
def test_ihc_rows_exact(tokens):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows as op

    x = torch.randn(tokens, 4, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(8, 12288, device="cuda", dtype=torch.float32)
    scale = torch.randn(2, device="cuda", dtype=torch.float32)
    base = torch.randn(8, device="cuda", dtype=torch.float32)
    args = (x, weight, scale, base, 1.0, 1e-6, 1e-5)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        candidate = op._bound_pre()
        assert candidate is not op.core.triton_ihc_pre
        candidate(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output, post = candidate(*args)
        for _ in range(3):
            x.normal_()
            weight.normal_()
            graph.replay()
            expected, gates = op.core.triton_ihc_pre(*args)
            assert torch.equal(output, expected)
            assert torch.equal(post, gates)
