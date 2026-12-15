# SPDX-License-Identifier: Apache-2.0
"""gfx936 packed expert route preparation and Graph replay."""
import os

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.getenv("VLLM033_HCU_TEST") != "1", reason="requires prepared HCU runtime",
    ),
]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_graph_replay_matches_reference_over_every_padding_mask(dtype):
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
    from hcu_vllm_das.qwen4.w4a8_moe import Qwen4PackedMethod
    from hcu_vllm_das.qwen4.w4a8_routes import prepare_routes

    method = Qwen4PackedMethod.__new__(Qwen4PackedMethod)
    x = torch.randn(256, 2048, dtype=torch.bfloat16, device="cuda")
    w = torch.rand(256, 8, dtype=torch.float32, device=x.device)
    ids = torch.arange(8, dtype=dtype, device=x.device).expand(256, 8).clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        prepare_routes(x, w, ids)
        with torch.cuda.graph(graph, stream=stream):
            actual = prepare_routes(x, w, ids)
    torch.cuda.current_stream().wait_stream(stream)

    masks = (torch.arange(256, device=x.device)[:, None]
             >> torch.arange(8, device=x.device)[None, :]) & 1
    for offset in (0, 3, 248):
        ids.copy_(torch.arange(8, device=x.device) + offset)
        ids.masked_fill_(masks.bool(), -1)
        w.fill_(0.125)
        w[0].zero_()
        w.masked_fill_(ids < 0, torch.nan)
        x[0].fill_(torch.nan)
        x[-1].fill_(torch.nan)
        graph.replay()
        expected = HYV4FlashAiterW4A8Method._prepare_routes(method, x, w, ids, 256)
        routed = method._prepare_routes(x, w, ids, 256)
        for candidate in (actual, routed):
            torch.testing.assert_close(candidate, expected, rtol=0, atol=0, equal_nan=True)
