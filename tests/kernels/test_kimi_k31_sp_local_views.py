# SPDX-License-Identifier: Apache-2.0
"""Pending HCU parity/graph tests for strided read-only SP residual windows."""
import pytest
import torch

from vllm_hcu.patch.worker.op_opt._kimi_k3_sp_views import try_local_views


@pytest.mark.hcu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_blocks", [1, 16])
def test_native_attn_res_views_and_changed_input_graph(monkeypatch, dtype, num_blocks):
    if not torch.cuda.is_available():
        pytest.skip("requires a free HCU")
    from boltops.generic.triton.attn_res import attn_res
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    x = torch.randn(80, 7168, device="cuda", dtype=dtype)
    blocks = torch.randn(80, num_blocks * 2, 7168, device="cuda", dtype=dtype)[:, ::2]
    gamma = torch.ones(7168, device="cuda", dtype=dtype)
    q = torch.randn(7168, device="cuda", dtype=dtype) * .01

    def pipeline():
        p, b = try_local_views(x, blocks, tp_size=4, tp_rank=3)
        return attn_res(p, b, gamma, q, num_blocks, 1e-6)

    expected = attn_res(x[60:80].clone(), blocks[60:80].contiguous(), gamma, q, num_blocks, 1e-6)
    assert torch.equal(pipeline(), expected)
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = pipeline()
    x.add_(.25)
    blocks[:, 0].copy_(x)
    graph.replay()
    expected = attn_res(x[60:80].clone(), blocks[60:80].contiguous(), gamma, q, num_blocks, 1e-6)
    assert torch.equal(actual, expected)
