# SPDX-License-Identifier: Apache-2.0
"""Reused DMTP state must see the prefix copied by Core, not the last owner."""
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires gfx936"),
]


@pytest.mark.parametrize("hit", [4096, 4160])
def test_dmtp_prefix_reuse(monkeypatch, hit):
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    from hcu_vllm_das.qwen4_dmtp import _allow_private_ring
    from hcu_vllm_das.qwen4_dmtp_ops import flash_attn_provider

    monkeypatch.setenv("VLLM_HCU_DMTP_SELF_MANAGED_KV", "1")
    assert not _allow_private_ring(SimpleNamespace(enable_prefix_caching=True))
    fa = flash_attn_provider()
    if fa is None:
        pytest.skip("requires FlashAttention with native DMTP E5M2 reader and writer")
    end = hit + 64 + 4
    pages = (end + 255) // 256
    blocks = 1 + 2 * pages
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cache = torch.zeros((blocks, 2, 256, 512), device="cuda", dtype=torch.float8_e5m2)
        k, v = cache.transpose(1, 2).split(256, dim=-1)
        rows = torch.arange(end, device="cuda") + 256
        dst = rows + pages * 256
        table = torch.arange(1, pages + 1, device="cuda", dtype=torch.int32)[None, :]
        lens = torch.tensor([end], device="cuda", dtype=torch.int32)
        q = torch.ones((4, 16, 256), device="cuda", dtype=torch.bfloat16)
        x = torch.ones((end, 2, 256), device="cuda", dtype=torch.bfloat16)

        def read():
            return fa.dmtp_paged_attn_fp8_e5m2(
                q, k, v, table, lens, q_len=4, window_size=2048, kv_layout="NHD"
            )

        write = fa.store_kv_fp8_e5m2
        values = ((rows % 7) - 3).to(x.dtype)[:, None, None].expand_as(x).contiguous()
        write(x, values, k, v, rows, kv_layout="NHD")
        reference = read().clone()
        assert torch.isfinite(reference).all()
        table.add_(pages)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = read()
        for prior in (-2, 3):
            write(x, x * prior, k, v, dst, kv_layout="NHD")
            write(x[hit:], values[hit:], k, v, dst[hit:], kv_layout="NHD")
            assert not torch.equal(read(), reference)
            copy_kv_cache_blocks_inplace(
                [cache], blocks, [(i, i + pages) for i in range(1, (hit + 255) // 256 + 1)]
            )
            write(x[hit:], values[hit:], k, v, dst[hit:], kv_layout="NHD")
            assert torch.equal(v.flatten(0, 1).float()[rows], v.flatten(0, 1).float()[dst])
            assert torch.equal(read(), reference)
            graph.replay()
            assert torch.equal(out, reference)
    stream.synchronize()
