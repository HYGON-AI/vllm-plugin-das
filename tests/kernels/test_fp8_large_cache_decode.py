# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Numerical/Graph regression for qualified high-address E5M2 native decode."""

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is None,
        reason="requires HCU runtime",
    ),
]


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("query_dtype", [torch.bfloat16, torch.float8_e5m2])
@pytest.mark.parametrize("with_out", [False, True])
def test_high_address_e5m2_decode_and_changed_graph(
    monkeypatch,
    layout,
    query_dtype,
    with_out,
):
    from vllm_hcu.v1.attention import kv_cache_layout
    from vllm_hcu.v1.attention.backends import fa_utils

    monkeypatch.setattr(kv_cache_layout, "_worker_kv_cache_layout", layout)
    torch.manual_seed(20261210)
    shape = (2, 64, 256) if layout == "HND" else (64, 2, 256)
    storage = torch.empty(65535, 2, *shape, device="cuda", dtype=torch.float8_e5m2)
    table = torch.tensor(
        [[65534, -1234, -1234], [65533, 65532, 65531], [65530, 65529, 65528]],
        device="cuda",
        dtype=torch.int32,
    )
    for index in range(65528, 65535):
        storage[index].copy_(
            (torch.randn(2, *shape, device="cuda") * 0.3).to(storage.dtype)
        )
    logical = storage.permute(0, 1, 3, 2, 4) if layout == "HND" else storage
    key, value = logical.unbind(1)
    native = key.transpose(1, 2) if layout == "HND" else key
    assert fa_utils._page_view(native)[0].numel() > torch.iinfo(torch.int32).max
    query = (torch.randn(3, 16, 256, device="cuda") * 0.2).to(query_dtype)
    output = (
        torch.empty(3, 16, 512, device="cuda", dtype=torch.bfloat16)[..., ::2]
        if with_out
        else None
    )
    lengths = torch.tensor([0, 129, 190], device="cuda", dtype=torch.int32)
    cuq = torch.arange(4, device="cuda", dtype=torch.int32)
    qscale = (
        torch.tensor([0.75], device="cuda") if query_dtype != torch.bfloat16 else None
    )
    kscale, vscale = (
        torch.tensor([0.5], device="cuda"),
        torch.tensor([0.25], device="cuda"),
    )

    def run():
        return fa_utils.flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cuq,
            max_seqlen_q=1,
            max_seqlen_k=192,
            seqused_k=lengths,
            block_table=table,
            softmax_scale=256**-0.5,
            causal=True,
            q_descale=qscale,
            k_descale=kscale.expand(3, 2),
            v_descale=vscale.expand(3, 2),
        )

    def reference():
        rows = []
        for b, length in enumerate(lengths.cpu().tolist()):
            if not length:
                rows.append(torch.zeros(16, 256, device="cuda"))
                continue
            ids = table[b, : (length + 63) // 64].long()
            k = (
                key[ids].float().flatten(0, 1)[:length].repeat_interleave(8, dim=1)
                * kscale
            )
            v = (
                value[ids].float().flatten(0, 1)[:length].repeat_interleave(8, dim=1)
                * vscale
            )
            q = query[b].float() * (qscale if qscale is not None else 1.0)
            q = q.bfloat16().float()
            scores = torch.einsum("hd,lhd->hl", q, k) * 256**-0.5
            rows.append(torch.einsum("hl,lhd->hd", scores.softmax(-1), v))
        return torch.stack(rows)

    result = run()
    if with_out:
        assert result is output
    torch.testing.assert_close(result.float(), reference(), atol=0.003, rtol=0.04)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            result = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    table[1:].copy_(table[1:].roll(1, dims=1))
    lengths.copy_(torch.tensor([59, 120, 183], device="cuda", dtype=torch.int32))
    query.copy_((query.float() + 0.05).to(query.dtype))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(result.float(), reference(), atol=0.003, rtol=0.04)


@pytest.mark.parametrize("context", [4096, 24576])
@pytest.mark.parametrize("softmax_scale", [0.0, 256**-0.5])
def test_long_e5m2_decode_with_strided_query_and_metadata(
    monkeypatch,
    context,
    softmax_scale,
):
    from vllm_hcu.v1.attention import kv_cache_layout
    from vllm_hcu.v1.attention.backends import fa_utils

    monkeypatch.setattr(kv_cache_layout, "_worker_kv_cache_layout", "HND")
    torch.manual_seed(20261210)
    storage = torch.empty(65535, 2, 2, 64, 256, device="cuda", dtype=torch.float8_e5m2)
    pages = context // 64
    ids = torch.arange(65000, 65000 + pages, device="cuda", dtype=torch.int32)
    storage.view(torch.uint8).index_copy_(
        0,
        ids.long(),
        (torch.randn(pages, 2, 2, 64, 256, device="cuda") * 0.3)
        .to(storage.dtype)
        .view(torch.uint8),
    )
    key, value = storage.permute(0, 1, 3, 2, 4).unbind(1)
    query = torch.randn(1, 16, 512, device="cuda", dtype=torch.bfloat16)[..., ::2] * 0.2
    query = torch.stack((query, query), -1).flatten(-2)[..., ::2]
    table = torch.stack((ids, ids), -1).flatten()[None, ::2]
    cuq = torch.tensor([0, -99, 1, -99], device="cuda", dtype=torch.int32)[::2]
    lengths = torch.tensor([context, -99], device="cuda", dtype=torch.int32)[::2]
    kscale, vscale = (
        torch.tensor([0.5], device="cuda"),
        torch.tensor([0.25], device="cuda"),
    )
    actual = fa_utils.flash_attn_varlen_func(
        q=query,
        k=key,
        v=value,
        cu_seqlens_q=cuq,
        max_seqlen_q=1,
        max_seqlen_k=context,
        seqused_k=lengths,
        block_table=table,
        softmax_scale=softmax_scale,
        causal=True,
        k_descale=kscale,
        v_descale=vscale,
    )
    k = key[ids.long()].float().flatten(0, 1).repeat_interleave(8, dim=1) * kscale
    v = value[ids.long()].float().flatten(0, 1).repeat_interleave(8, dim=1) * vscale
    scores = torch.einsum("hd,lhd->hl", query[0].float(), k) * softmax_scale
    expected = torch.einsum("hl,lhd->hd", scores.softmax(-1), v)[None]
    torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.04)
