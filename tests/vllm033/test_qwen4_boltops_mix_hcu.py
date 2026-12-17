# SPDX-License-Identifier: Apache-2.0
"""Graph replay contract for the opt-in gfx936 Qwen4 TP1 path."""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires gfx936"),
]


@pytest.mark.parametrize("rows,inject", [(24, True), (2176, False)])
@torch.inference_mode()
def test_bolt_mix_replay(rows, inject):
    from boltops.generic.triton.hc_combine import hc_combine_and_mix
    from hcu_vllm_das import qwen4_new_kernels as provider

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx936"
    # Build the same ops used by the installer without replacing class methods.
    with_inj, no_inj, _, _ = provider._build_hc_tp1_ops(hc_combine_and_mix, None)
    op = with_inj if inject else no_inj
    stream = torch.cuda.Stream()

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    with torch.cuda.stream(stream):
        x, block = rand(rows, 8192), rand(rows, 2048)
        prev = rand(rows, 272)[:, 256:260]
        norm = rand(8192)
        down, up = rand(272 if inject else 256, 8192) / 90, rand(8192, 256) / 16
        inputs = (x, block, prev, norm, down, up, 1e-6)
        for _ in range(3):
            op(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = op(*inputs)
        for _ in range(2):
            x.normal_()
            prev.normal_()
            block.normal_()
            graph.replay()
            expected = hc_combine_and_mix(block, x, prev, norm, down, up, use_combine=inject)
            assert len(actual) == (3 if inject else 2)
            for output, reference in zip(actual, expected):
                assert output.isfinite().all()
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
