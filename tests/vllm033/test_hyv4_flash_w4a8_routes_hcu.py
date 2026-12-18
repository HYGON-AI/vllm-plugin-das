# SPDX-License-Identifier: Apache-2.0
"""Compare replayed HY4 packed routing to the unfused tensor implementation."""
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
def test_hy4_graph_all_top16_padding_masks(dtype):
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
    from hcu_vllm_das.moe.packed_routes import prepare_routes

    method = HYV4FlashAiterW4A8Method.__new__(HYV4FlashAiterW4A8Method)
    method._use_packed_routes = True  # This kernel fixture bypasses create_weights.
    batch = 4096
    x = torch.randn(batch, 1536, dtype=torch.bfloat16, device="cuda")
    weights = torch.rand(batch, 16, dtype=torch.float32, device=x.device)
    slots = torch.arange(16, device=x.device, dtype=dtype)
    ids = slots.expand(batch, 16).clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        prepare_routes(x, weights, ids, experts=512)
        with torch.cuda.graph(graph, stream=stream):
            actual = prepare_routes(x, weights, ids, experts=512)
    torch.cuda.current_stream().wait_stream(stream)

    for start in range(0, 1 << 16, batch):
        masks = torch.arange(start, start + batch, device=x.device)[:, None]
        holes = ((masks >> slots) & 1).bool()
        for offset in (0, 7, 496):
            ids.copy_(slots + offset)
            ids.masked_fill_(holes, -1)
            weights.fill_(0.125)
            weights[0].zero_()
            weights[2, 0] = torch.nan
            weights.masked_fill_(holes, torch.nan)
            x[0].fill_(torch.nan)
            x[-1].fill_(torch.nan)
            graph.replay()
            expected = method._prepare_routes_reference(x, weights, ids, 512)
            for result in (actual, method._prepare_routes(x, weights, ids, 512)):
                torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True)
