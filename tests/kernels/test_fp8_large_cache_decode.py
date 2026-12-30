# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Numerical/Graph regression for qualified high-address E5M2 native decode."""

import math

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is None,
        reason="requires HCU runtime",
    ),
]


@pytest.fixture(autouse=True)
def enable_legacy_pa(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", "1")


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
        torch.tensor([1.0], device="cuda"),
        torch.tensor([0.25], device="cuda"),
    )

    from types import SimpleNamespace
    from vllm_hcu.v1.attention._legacy_pa_scale import with_legacy_unit_k_scale

    @with_legacy_unit_k_scale
    def _run(_, layer):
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

    def run():
        return _run(None, SimpleNamespace(_k_scale_float=1.))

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


@pytest.mark.parametrize(
    "page_count,k_scale,eligible",
    [(65535, 0.5, False), (32769, 1.0, True), (65535, 1.0, True), (65536, 1.0, False)],
)
@pytest.mark.parametrize("context", [4096, 24576])
@pytest.mark.parametrize("softmax_scale", [0.0, 256**-0.5])
def test_long_e5m2_decode_with_strided_query_and_metadata(
    monkeypatch,
    page_count,
    k_scale,
    eligible,
    context,
    softmax_scale,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_hcu.v1.attention._flash_attn_compat import (
        supports_legacy_strided_e5m2_pa,
    )
    from vllm_hcu.v1.attention._legacy_pa_scale import with_legacy_unit_k_scale
    from vllm_hcu.v1.attention import kv_cache_layout
    from vllm_hcu.v1.attention.backends import fa_utils

    monkeypatch.setattr(kv_cache_layout, "_worker_kv_cache_layout", "HND")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    vendor = Mock(wraps=fa_utils._flash_attn_varlen_func)
    vendor.__wrapped__ = fa_utils._flash_attn_varlen_func
    fallback = Mock(wraps=fa_utils._run_stride_aware_paged_attention)
    # The layout adapter captures its vendor at construction time.
    monkeypatch.setattr(fa_utils, "_flash_attn_varlen_func", vendor)
    dispatch = fa_utils._with_kv_cache_layout(vendor, "flash_attn_varlen_func")
    monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention", fallback)
    torch.manual_seed(20261210)
    storage = torch.empty(page_count, 2, 2, 64, 256, device="cuda", dtype=torch.float8_e5m2)
    pages = context // 64
    ids = torch.arange(page_count - pages, page_count, device="cuda", dtype=torch.int32)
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
        torch.tensor([k_scale], device="cuda"),
        torch.tensor([0.25], device="cuda"),
    )

    @with_legacy_unit_k_scale
    def run(_, layer):
        return dispatch(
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

    actual = run(None, SimpleNamespace(_k_scale_float=k_scale))
    # Geometry alone cannot qualify a vendor ABI. Other supported builds
    # must still execute and pass the same numerical comparison.
    if eligible and supports_legacy_strided_e5m2_pa(query.device):
        vendor.assert_called_once()
        assert vendor.call_args.kwargs["k"].stride(0) == key.stride(0)
        fallback.assert_not_called()
    else:
        fallback.assert_called_once()
        vendor.assert_not_called()
    k = key[ids.long()].float().flatten(0, 1).repeat_interleave(8, dim=1) * kscale
    v = value[ids.long()].float().flatten(0, 1).repeat_interleave(8, dim=1) * vscale
    scores = torch.einsum("hd,lhd->hl", query[0].float(), k) * softmax_scale
    expected = torch.einsum("hl,lhd->hd", scores.softmax(-1), v)[None]
    torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.04)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("kscale_value", [1., .75])
@pytest.mark.parametrize("master", [False, True])
def test_large_cancelling_scores_rank4_scales_changed_graph(monkeypatch, layout, kscale_value, master):
    from types import SimpleNamespace
    from vllm_hcu.v1.attention import kv_cache_layout
    from vllm_hcu.v1.attention.backends import fa_utils
    from vllm_hcu.v1.attention._legacy_pa_scale import with_legacy_unit_k_scale
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(int(master)))
    monkeypatch.setattr(kv_cache_layout, "_worker_kv_cache_layout", layout)
    shape = (2, 64, 256) if layout == "HND" else (64, 2, 256)
    storage = torch.empty(32769, 2, *shape, device="cuda", dtype=torch.float8_e5m2)
    storage[32767:].view(torch.uint8).zero_()
    logical = storage.permute(0, 1, 3, 2, 4) if layout == "HND" else storage
    key, value = logical.unbind(1)
    pattern = torch.tensor([3., -2.], device="cuda").repeat(128)
    key[32768, 0].copy_(pattern.expand(2, -1))
    key[32768, 1].copy_((-pattern).expand(2, -1))
    value[32768, 0].view(torch.uint8).fill_(0x3c)
    value[32768, 1].view(torch.uint8).fill_(0xbc)
    q = torch.tensor([1.015625, 1.5234375], device="cuda", dtype=torch.bfloat16).repeat(128).expand(2, 16, -1).contiguous()
    lengths = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    table = torch.tensor([[32768], [32767]], device="cuda", dtype=torch.int32)
    cu = torch.arange(3, device="cuda", dtype=torch.int32)
    ks = torch.full((1, 1, 1, 1), kscale_value, device="cuda")
    vs = torch.full_like(ks, .25)
    # Non-unit/unknown scale captures Core's device-scalar path; changing the
    # K scale there is supported. Unit host metadata stays fixed and unit.
    @with_legacy_unit_k_scale
    def run(_, layer):
        return fa_utils.flash_attn_varlen_func(q=q, k=key, v=value,
            cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=lengths,
            max_seqlen_k=2, block_table=table, causal=True,
            softmax_scale=1/16, k_descale=ks, v_descale=vs)
    layer = SimpleNamespace(_k_scale_float=kscale_value)
    for _ in range(3):out = run(None, layer)
    torch.cuda.synchronize()
    # Each [3, -2] pair has exactly cancelling scores for this BF16 query.
    # Both live KV tokens therefore have probability 1/2; batch 1 is empty.
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[0].fill_((1.0 + -1.0) / 2 * 0.25)
    torch.testing.assert_close(out.float(), expected, atol=.003, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out = run(None, layer)
    out.fill_(float("nan"))
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=.003, rtol=0)
    # Keep the zero-score query/key construction, but make the value mean
    # nonzero so stale output, wrong scales and the moved empty row are visible.
    value[32768, 1].view(torch.uint8).fill_(0x38)  # E5M2 +0.5
    vs.fill_(.5)
    if kscale_value != 1.:ks.fill_(.5)
    lengths.copy_(torch.tensor([0, 2], device="cuda", dtype=torch.int32))
    table.copy_(torch.tensor([[32767], [32768]], device="cuda", dtype=torch.int32))
    changed_expected = torch.zeros_like(expected)
    changed_expected[1].fill_((1.0 + 0.5) / 2 * 0.5)
    assert not torch.equal(changed_expected, expected)
    changed_out = run(None, layer)
    torch.testing.assert_close(changed_out.float(), changed_expected, atol=.003, rtol=0)
    out.fill_(float("nan"))
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), changed_expected, atol=.003, rtol=0)

    if kscale_value != 1.0:
        # Isolate K scale on the captured graph. The two logits are now
        # +/- (4 * 3 / 16) * scale, with scaled values 0.5 and 0.25.
        q.zero_()
        q[1, :, 0].fill_(4.0)
        atol = 0.003
        previous = None
        for scale in (kscale_value, 0.5):
            ks.fill_(scale)
            reference = 0.375 + 0.125 * math.tanh(0.75 * scale)
            if previous is not None:
                assert abs(reference - previous) > 2 * atol
            previous = reference
            changed_expected[1].fill_(reference)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out.float(), changed_expected, atol=atol, rtol=0)
