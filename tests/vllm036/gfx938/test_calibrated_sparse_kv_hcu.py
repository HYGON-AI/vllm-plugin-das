# SPDX-License-Identifier: Apache-2.0
"""Calibrated HCU sparse KV insertion and Core decode across a page boundary."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.models.minimax_m3_kv import _store

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("skip", [False, True])
def test_nonunit_sparse_kv_replay(skip):
    from vllm.models.minimax_m3.common.ops.sparse_attn import minimax_m3_sparse_attn_decode

    dev = "cuda"
    cache = torch.zeros((2, 1, 128, 256), device=dev, dtype=torch.float8_e4m3fn)
    aux = torch.zeros((2, 128, 128), device=dev, dtype=torch.bfloat16)
    side = SimpleNamespace(kv_cache=aux, prefix="index")
    layer = SimpleNamespace(
        layer_name="main", q_size=1024, kv_size=128, head_dim=128, num_kv_heads=1,
        index_q_size=128, skip_index_topk=skip, kv_cache=cache, kv_cache_dtype="fp8_e4m3",
        _k_scale=torch.tensor(0.125, device=dev), _v_scale=torch.tensor(0.375, device=dev),
        indexer=None if skip else SimpleNamespace(index_cache=side),
    )
    slots = {"main": torch.tensor([127, 128, 129, -1], device=dev)}
    if not skip:
        slots["index"] = torch.tensor([1, -1, 128, 0], device=dev)
    x = torch.ones((4, 1536), device=dev, dtype=torch.bfloat16)
    x[:, 1152:1280] = -3
    x[:, 1408:] = 7
    query = torch.full((1, 8, 128), 0.125, device=dev, dtype=torch.bfloat16)
    table = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    selected = table.unsqueeze(0)
    lengths = torch.tensor([130], dtype=torch.int32, device=dev)

    def check(factor):
        expected = torch.zeros(256, 256)
        expected[127:130, :128] = 8 * factor
        expected[127:130, 128:] = -8 * factor
        ref_index = torch.zeros(256, 128)
        if not skip:
            ref_index[[0, 1, 128]] = 7 * factor
        torch.testing.assert_close(cache.float().cpu().view(256, 256), expected, rtol=0, atol=0)
        torch.testing.assert_close(aux.float().cpu().view(256, 128), ref_index, rtol=0, atol=0)
        out = torch.empty_like(query)
        scale = 128 ** -0.5
        minimax_m3_sparse_attn_decode(
            query, cache, selected, table, lengths, 1, scale, out, 1,
            k_scale=layer._k_scale, v_scale=layer._v_scale,
        )
        k, v = expected[:130].chunk(2, dim=-1)
        probs = (query.cpu().float() @ (k.T * 0.125) * scale).softmax(-1)
        torch.testing.assert_close(out.cpu().float(), probs @ (v * 0.375), rtol=0.01, atol=0.005)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _store(layer, x, slots)
        check(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _store(layer, x, slots)
        for factor in (2, 4):
            x.mul_(2)
            graph.replay()
            check(factor)
