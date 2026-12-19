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


@pytest.mark.parametrize("rank,rows", [
    (None, 96), (None, 240), (None, 4069), (None, 4070),
    (None, 4096), (None, 8192), (0, 4096), (0, 8192), (3, 4096), (3, 8192),
])
def test_ep_prefill_local_activation_replay(rank, rows, monkeypatch):
    from aiter.fused_moe_c import per_token_quant_int8
    from aiter.ops.triton.moe_activation import _apply_activation
    from hcu_vllm_das.models.hy_v4_flash.ep_prefill import _local_act_quant

    for k in ("AITER_PTQ_I8_BACKEND", "AITER_PTQ_I8_HIP_MAX_ELEMS"):
        monkeypatch.delenv(k, raising=False)
    n = rows * 16
    x = torch.empty((n, 768), dtype=torch.bfloat16, device="cuda")
    ids = torch.empty(n, dtype=torch.int32, device="cuda")
    y = torch.empty((n, 384), dtype=torch.int8, device="cuda")
    scales = torch.empty((n, 1), dtype=torch.float32, device="cuda")
    first = 0 if rank is None else rank * 128

    def launch():
        _local_act_quant[(n,)](
            x, ids, y, scales, None if rank is None else first, 10.,
            HIP_SCALE=y.numel() < 25_000_000, num_warps=2,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x.zero_()
        ids.fill_(first)
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()
        for offset in (first, (first + 128) % 512, None):
            x.normal_(0, 7)
            x[0].zero_()
            if offset is None:
                ids.random_(0, 512)
            else:
                ids.fill_(offset)
            remote = ((ids < first) | (ids >= first + 128)).view(-1, 1)
            if rank is None:
                remote.zero_()
            x.masked_fill_(remote, float("nan"))
            graph.replay()
            ref = torch.empty((n, 384), device="cuda", dtype=torch.bfloat16)
            _apply_activation(activation="silu", is_gated=True, activated_out=ref,
                              ffn1_out_2d=x, gemm1_alpha=None, gemm1_limit=10.)
            ref.masked_fill_(remote, 0)
            q, scale = per_token_quant_int8(ref)
            assert torch.equal(y, q)
            assert torch.equal(scales, scale)
