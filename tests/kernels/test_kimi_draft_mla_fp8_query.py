# SPDX-License-Identifier: Apache-2.0
"""Compare the real draft backend with CAT, including scales and graph replay."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.platforms.hcu import on_gfx938
from vllm_hcu.v1.attention.backends.mla.flashmla import FlashMLAImpl
from vllm_hcu.v1.attention.ops.flashmla import get_mla_metadata_dense_fp8
from vllm_hcu.v1.attention.ops.mla_fp8_query import cast_cat_query_fp8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not on_gfx938(), reason="requires gfx938"
)


def _inputs(bs=2, length=7):
    torch.manual_seed(1128)
    q = (torch.randn(bs * length, 24, 576, device="cuda") * 4).bfloat16()
    # A physical page has padding, as in the service's shared KV pool.
    backing = torch.empty(8, 64 * 576 + 4096, device="cuda", dtype=torch.uint8)
    kv = backing[:, :64 * 576].view(8, 64, 576)
    kv.copy_((torch.randn(8, 64, 576, device="cuda") * .2)
             .to(torch.float8_e4m3fn).view(torch.uint8))
    lens = 256 - torch.arange(bs, device="cuda", dtype=torch.int32) * 27
    table = (torch.arange(5, device="cuda", dtype=torch.int32)[None, :]
             + torch.arange(bs, device="cuda", dtype=torch.int32)[:, None]) % 8
    tile, splits = get_mla_metadata_dense_fp8(lens, length * 24, 1)
    meta = SimpleNamespace(causal=True, num_decodes=bs,
        num_decode_tokens=bs * length, decode=SimpleNamespace(
            block_table=table, seq_lens=lens, scheduler_metadata=SimpleNamespace(
                tile_scheduler_metadata=tile, num_splits=splits)))
    impl = FlashMLAImpl.__new__(FlashMLAImpl)
    impl.kv_cache_dtype = "fp8_e4m3"
    impl.kv_lora_rank = 512
    impl.scale = 576 ** -.5
    layer = SimpleNamespace(_q_scale=torch.ones(1, device="cuda"),
                            _k_scale=torch.ones(1, device="cuda"))
    return impl, q, kv, meta, layer


def _check(actual, expected):
    out, lse = actual
    gold, gold_lse = expected
    assert out.dtype == gold.dtype == torch.bfloat16
    assert torch.equal(torch.isnan(out), torch.isnan(gold))
    torch.testing.assert_close(out, gold, rtol=.015, atol=1e-3, equal_nan=True)
    torch.testing.assert_close(lse, gold_lse, rtol=1e-5, atol=1e-5, equal_nan=True)


@pytest.mark.parametrize("scale_q,scale_k,length", [
    (1., 1., 7), (.125, .25, 7), (8., 4., 7), (.37, 2.7, 7), (1., 1., 1)])
def test_real_backend_matches_cat(monkeypatch, scale_q, scale_k, length):
    impl, q, kv, meta, layer = _inputs(length=length)
    layer._q_scale.fill_(scale_q)
    layer._k_scale.fill_(scale_k)
    monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "0")
    expected = impl.forward_mqa(q, kv, meta, layer)
    monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "1")
    _check(impl.forward_mqa(q, kv, meta, layer), expected)


def test_cat_cast_overflow_midpoint():
    x = torch.tensor([-float("inf"), -466., -464., -448., -1., 0., 1.,
                      448., 464., 466., float("inf"), float("nan")],
                     device="cuda", dtype=torch.bfloat16)
    actual = cast_cat_query_fp8(x).float()
    expected = torch.tensor([float("nan"), float("nan"), -448., -448., -1.,
                             0., 1., 448., 448., float("nan"),
                             float("nan"), float("nan")], device="cuda")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_backend_preserves_cat_overflow(monkeypatch):
    impl, q, kv, meta, layer = _inputs()
    q[0, 0, 0] = 466
    monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "0")
    expected = impl.forward_mqa(q, kv, meta, layer)
    monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "1")
    _check(impl.forward_mqa(q, kv, meta, layer), expected)


def test_graph_replay_updates_query_lengths_tables_and_scales(monkeypatch):
    impl, q, kv, meta, layer = _inputs()
    monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "1")
    impl.forward_mqa(q, kv, meta, layer)
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual = impl.forward_mqa(q, kv, meta, layer)
    for shift, sq, sk in [(0, 1., 1.), (19, .37, 2.7), (37, .125, .25)]:
        q.mul_(.75)
        layer._q_scale.fill_(sq)
        layer._k_scale.fill_(sk)
        meta.decode.seq_lens.copy_(256 - shift - torch.arange(
            2, device="cuda", dtype=torch.int32) * 27)
        meta.decode.block_table.add_(1).remainder_(8)
        tile, splits = get_mla_metadata_dense_fp8(meta.decode.seq_lens, 7 * 24, 1)
        scheduler = meta.decode.scheduler_metadata
        scheduler.tile_scheduler_metadata.copy_(tile)
        scheduler.num_splits.copy_(splits)
        graph.replay()
        monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "0")
        expected = impl.forward_mqa(q, kv, meta, layer)
        _check(actual, expected)
        monkeypatch.setenv("VLLM_HCU_K3_DSPARK_FP8_QUERY", "1")
