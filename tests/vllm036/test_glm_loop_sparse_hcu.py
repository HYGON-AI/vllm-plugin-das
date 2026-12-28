# SPDX-License-Identifier: Apache-2.0
"""D576 sparse attention with discontiguous pages and an empty attention bank."""
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("width", [128, 2048])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_local_sparse_queries_and_lse(width, use_fp8):
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    from vllm.platforms import current_platform
    from hcu_vllm_das.models.glm_loop.hcu.local_sparse import local_attention

    torch.manual_seed(36)
    q = torch.randn(3, 64, 576, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(6, 64, 576, device="cuda", dtype=torch.bfloat16)[::2]
    scale = torch.tensor(0.5 if use_fp8 else 1., device="cuda")
    if use_fp8:
        dtype = current_platform.fp8_dtype()
        q, cache = q.to(dtype), cache.to(dtype)
    layer = NS(_k_scale=scale, _q_scale=scale, impl=NS(scale=0.06))

    def indices(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    metadata = NS(block_size=64, block_table=indices([[2, 0], [1, 2]]),
                  req_id_per_token=indices([0, 1, 0]))
    ids = torch.full((3, width), -1, device="cuda", dtype=torch.int32)
    ids[:2, :3] = indices([[0, 63, 64], [2, 64, 65]])
    out, lse = local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    values = cache.float().flatten(0, 1)[indices([[128, 191, 0], [66, 128, 129]])] * scale
    logits = (q[:2].float() * scale) @ values.transpose(-1, -2) * 0.06
    expected = logits.softmax(-1) @ values[:, :, :512]
    torch.testing.assert_close(out[:2].float(), expected, atol=0.03, rtol=0.01)
    torch.testing.assert_close(lse[:2], logits.logsumexp(-1), atol=1e-4, rtol=1e-4)
    assert not out[2].count_nonzero() and torch.isneginf(lse[2]).all()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        local_attention(flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replay_out, replay_lse = local_attention(
            flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
        )
    ids[0, :3] = indices([4, 5, 6])
    graph.replay()
    eager_out, eager_lse = local_attention(
        flash_mla_sparse_fwd, q, cache, ids, metadata, layer, layer,
    )
    assert not torch.equal(out[0], eager_out[0])
    torch.testing.assert_close(replay_out, eager_out)
    torch.testing.assert_close(replay_lse, eager_lse)
