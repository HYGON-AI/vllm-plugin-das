"""Strict PA consumes dense page views without copying the shared KV cache."""

import pytest
import torch


@pytest.mark.parametrize("layout", ("bhsd", "bshd"))
@pytest.mark.parametrize("gap", (2, 3))
def test_page_remapping_preserves_offsets_aliases_and_page_contents(layout, gap):
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    shape = (4, 2, 64, 8) if layout == "bhsd" else (4, 64, 2, 8)
    page = 2 * 64 * 8
    backing = torch.arange(23 + 4 * gap * page + 17, dtype=torch.float32)
    dense = torch.empty(shape).stride()
    k = torch.as_strided(backing, shape, (gap * page, *dense[1:]), 23)
    v = torch.as_strided(backing, shape, (gap * page, *dense[1:]), 23 + page)
    table = torch.tensor([[3, 0, 2], [1, 2, 0]], dtype=torch.int32)
    original = table.clone()
    q = torch.randn(2, 8, 8)[:, ::2]
    output_backing = torch.full((2, 8, 8), -9.)
    output = output_backing[:, ::2]
    lengths = torch.tensor([70, 0, 90, 0], dtype=torch.int32)[::2]
    def vendor(**kw):
        for name in ("q", "k", "v", "out", "block_table", "seqused_k"):
            assert kw[name].is_contiguous(), name
        assert kw["k"].data_ptr() == k.data_ptr()
        assert kw["v"].data_ptr() == v.data_ptr()
        for b in range(4):
            torch.testing.assert_close(kw["k"][gap * b], k[b])
            torch.testing.assert_close(kw["v"][gap * b], v[b])
        torch.testing.assert_close(kw["block_table"], original * gap)
        kw["out"].fill_(7)
        return kw["out"]
    result = run_paged_attention(vendor, {"q": q, "k": k, "v": v, "out": output,
        "block_table": table, "seqused_k": lengths, "max_seqlen_q": 1, "layout": layout})
    assert result is output
    assert bool((output == 7).all())
    assert bool((output_backing[:, 1::2] == -9).all())
    torch.testing.assert_close(table, original)


def test_dense_pages_keep_original_table_and_output():
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    key = torch.empty(3, 64, 2, 8)
    output = torch.empty(2, 4, 8)
    table = torch.zeros((2, 1), dtype=torch.int32)
    def vendor(**kw):
        assert kw["k"] is key and kw["v"] is key
        assert kw["out"] is output and kw["block_table"] is table
        return output
    assert run_paged_attention(vendor, {"q": output, "k": key, "v": key, "out": output,
        "block_table": table, "seqused_k": torch.ones(2, dtype=torch.int32),
        "max_seqlen_q": 1, "layout": "bshd"}) is output


def test_prefill_is_forwarded_without_reindexing():
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    arguments = {"max_seqlen_q": 2, "block_table": object()}
    assert run_paged_attention(lambda **kw: kw, arguments) == arguments


def test_incompatible_page_strides_are_rejected_without_cache_copy():
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    k = torch.empty(8, 64, 2, 8)[::2]
    v = torch.empty(12, 64, 2, 8)[::3]
    with pytest.raises(ValueError, match="same page stride"):
        run_paged_attention(lambda **kw: pytest.fail("must reject"),
            {"q": torch.empty(1, 4, 8), "k": k, "v": v, "max_seqlen_q": 1,
                 "block_table": torch.zeros(1, 1, dtype=torch.int32), "layout": "bshd"})



@pytest.mark.parametrize('reason', ['subpage', 'oversized'])
@pytest.mark.parametrize('layout', ['bhsd', 'bshd'])
@pytest.mark.parametrize('output_kind', ['none', 'contiguous', 'strided'])
def test_stride_aware_routing_preserves_original_cache_and_metadata(
    monkeypatch, reason, layout, output_kind,
):
    import sys
    from types import SimpleNamespace

    from hcu_vllm_das.attention import oversized_pa
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    shape = (3, 2, 64, 8) if layout == 'bhsd' else (3, 64, 2, 8)
    strides = torch.empty(shape).stride()
    cache = torch.empty_strided(shape, (2 * 1024 + (64 if reason == 'subpage' else 0), *strides[1:]))
    if reason == 'oversized':
        monkeypatch.setattr(oversized_pa, '_INT32_MAX', 1)
    query = torch.randn(2, 8, 8)[:, ::2]
    backing = torch.full((2, 8, 8), -9.)
    output = (None if output_kind == 'none' else
              backing[:, ::2] if output_kind == 'strided' else torch.empty_like(query))
    table = torch.tensor([[2, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.int32)[:, ::2]
    original = table.clone()
    lengths = torch.tensor([64, 0, 64, 0], dtype=torch.int32)[::2]
    cuq = torch.tensor([0, 0, 1, 0, 2, 0], dtype=torch.int32)[::2]
    calls = []

    def unified(**kw):
        calls.append(kw)
        expected = cache.transpose(1, 2) if layout == 'bhsd' else cache
        assert kw['k'].data_ptr() == cache.data_ptr()
        assert kw['k'].stride() == expected.stride()
        assert kw['v'].data_ptr() == cache.data_ptr()
        torch.testing.assert_close(kw['block_table'], original)
        torch.testing.assert_close(kw['seqused_k'], lengths)
        torch.testing.assert_close(kw['cu_seqlens_q'], cuq)
        for name in ('q', 'block_table', 'seqused_k', 'cu_seqlens_q', 'out'):
            assert kw[name].is_contiguous(), name
        assert kw['softmax_scale'] == .25 and kw['causal']
        kw['out'].fill_(3)

    monkeypatch.setitem(sys.modules,
        'vllm.v1.attention.ops.triton_unified_attention',
        SimpleNamespace(unified_attention=unified))
    arguments = {"q": query, "k": cache, "v": cache, "out": output,
        "max_seqlen_q": 1, "max_seqlen_k": 128, "cu_seqlens_q": cuq,
        "seqused_k": lengths, "block_table": table, "layout": layout,
        "causal": True, "softmax_scale": .25}
    result = run_paged_attention(lambda **kw: pytest.fail('vendor must not run'), arguments)
    assert len(calls) == 1
    assert bool((result == 3).all())
    if output is not None:
        assert result is output
    if output_kind == 'strided':
        assert bool((backing[:, 1::2] == -9).all())
    torch.testing.assert_close(table, original)
    assert arguments['block_table'] is table and arguments['out'] is output


@pytest.mark.parametrize('dtype', [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16])
def test_vendor_span_boundary_without_allocating_large_cache(dtype):
    from hcu_vllm_das.attention.oversized_pa import exceeds_vendor_int32_span

    size = torch.empty((), dtype=dtype).element_size()
    at_limit = torch.empty((2**31 - 1) // size, device='meta', dtype=dtype)
    above = torch.empty((2**31 - 1) // size + 1, device='meta', dtype=dtype)
    assert not exceeds_vendor_int32_span(at_limit, None)
    assert exceeds_vendor_int32_span(at_limit, above)


@pytest.mark.parametrize('reason', ['subpage', 'oversized'])
@pytest.mark.parametrize('output_kind', ['none', 'contiguous', 'strided'])
def test_lse_fallback_preserves_tuple_and_original_cache(monkeypatch, reason, output_kind):
    from hcu_vllm_das.attention import e4m3_attention, oversized_pa
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    cache = torch.empty_strided((3, 64, 2, 8),
        (2048 + (64 if reason == 'subpage' else 0), 16, 8, 1))
    if reason == 'oversized':
        monkeypatch.setattr(oversized_pa, '_INT32_MAX', 1)
    query = torch.randn(2, 4, 8)
    backing = torch.full((2, 8, 8), -9.)
    output = (None if output_kind == 'none' else
              backing[:, ::2] if output_kind == 'strided' else torch.empty_like(query))
    table = torch.tensor([[2, 0], [1, 0]], dtype=torch.int32)[:, ::2]
    lse = torch.randn(4, 2)
    auxiliary = torch.empty(0)

    def chunk(vendor, kw):
        assert kw['k'] is cache and kw['v'] is cache
        assert kw['block_table'] is table
        assert kw['return_softmax_lse'] is True
        kw['out'].fill_(7)
        return kw['out'], lse, auxiliary

    monkeypatch.setattr(e4m3_attention, '_prefill_chunk', chunk)
    arguments = {"q": query, "k": cache, "v": cache, "out": output, "layout": 'bshd',
        "max_seqlen_q": 1, "max_seqlen_k": 128, "block_table": table,
        "cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
        "return_softmax_lse": True}
    result = run_paged_attention(lambda **kw: pytest.fail('PA must not run'), arguments)
    assert isinstance(result, tuple) and len(result) == 3
    assert result[1] is lse and result[2] is auxiliary
    assert bool((result[0] == 7).all())
    if output is not None:
        assert result[0] is output
    assert arguments['out'] is output
    if output_kind == 'strided':
        assert bool((backing[:, 1::2] == -9).all())


@pytest.mark.parametrize('dtype', [torch.float8_e4m3fn, torch.float8_e5m2])
def test_stride_aware_fp8_query_and_cache_descales_reach_core(monkeypatch, dtype):
    import sys
    from types import SimpleNamespace

    from hcu_vllm_das.attention.oversized_pa import run_stride_aware_paged_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    query = torch.ones(2, 4, 8).to(dtype)
    key = torch.ones(3, 64, 2, 8).to(dtype)
    value = torch.ones_like(key)
    qs, ks, vs = (torch.tensor([scale]) for scale in (.5, 2., 3.))

    def unified(**kw):
        torch.testing.assert_close(kw['q'], query.float().mul(qs).to(torch.bfloat16))
        assert kw['q_descale'] is None
        assert kw['k_descale'] is ks and kw['v_descale'] is vs
        assert kw['kv_quant_mode'] == KVQuantMode.FP8_PER_TENSOR
        assert kw['k'] is key and kw['v'] is value
        kw['out'].fill_(5)

    monkeypatch.setitem(sys.modules,
        'vllm.v1.attention.ops.triton_unified_attention',
        SimpleNamespace(unified_attention=unified))
    result = run_stride_aware_paged_attention({"q": query, "k": key, "v": value,
        "q_descale": qs, "k_descale": ks, "v_descale": vs,
        "cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
        "max_seqlen_q": 1, "max_seqlen_k": 64,
        "block_table": torch.tensor([[0], [1]], dtype=torch.int32)})
    assert result.dtype == torch.bfloat16 and bool((result == 5).all())
