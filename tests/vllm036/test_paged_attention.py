"""Strict PA consumes dense page views without copying the shared KV cache."""

import pytest
import torch


@pytest.mark.parametrize("case,expected,vendor_layout", [
    ("single", "LBHNC", "bhsd"),
    ("multi", "LBHNC", "bhsd"),
    ("explicit-nhd", "LBNHC", "bshd"),
    ("mixed", "LBNHC", "bshd"),
])
def test_core_layout_reaches_paged_flash_attention(
    monkeypatch, case, expected, vendor_layout,
):
    import sys
    from importlib import import_module
    from types import SimpleNamespace

    from hcu_vllm_das import attention
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        record_kv_cache_layout,
        resolve_kv_cache_layout,
    )

    # Other FA tests import the plugin against a synthetic attention API.
    name = "hcu_vllm_das.attention.flash_attn"
    monkeypatch.delattr(attention, "flash_attn", raising=False)
    monkeypatch.delitem(sys.modules, name, raising=False)
    flash = import_module(name)
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    if case == "explicit-nhd":
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "NHD")

    workers = [[flash.HcuFlashAttentionBackend]]
    if case in ("multi", "mixed"):
        workers.append([flash.HcuFlashAttentionBackend])
    if case == "mixed":
        from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend

        workers[-1].append(TurboQuantAttentionBackend)

    reports = [[m.name for m in get_supported_kv_cache_layouts(group)] for group in workers]
    config = SimpleNamespace(cache_config=CacheConfig(), kv_transfer_config=None)
    layout = resolve_kv_cache_layout(config, reports)
    assert layout.name == config.cache_config.kv_cache_layout == expected

    impl = flash.HcuFlashAttentionImpl(
        num_heads=4, head_size=64, scale=0.125, num_kv_heads=2,
    )
    impl.cache_config = CacheConfig()
    record_kv_cache_layout(impl.cache_config, layout.name)
    order = layout.layer_view_order
    logical = torch.empty((2, 2, 64, 128), dtype=torch.bfloat16)
    packed = logical.permute(order).contiguous().permute(order)
    key, value = impl._get_kv_cache_views(packed)
    query = torch.empty((1, 4, 64), dtype=torch.bfloat16)
    calls = []

    def vendor(**kwargs):
        calls.append(kwargs["layout"])
        return kwargs["out"]

    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
    impl._run_flash_attention(
        q=query, k=key, v=value, out=torch.empty_like(query), max_seqlen_q=1,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        seqused_k=torch.ones(1, dtype=torch.int32),
    )
    assert calls == [vendor_layout]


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


@pytest.mark.parametrize("layout", ("bhsd", "bshd"))
@pytest.mark.parametrize("dtype,cache_dtype,page,gather", [
    (torch.float16, torch.float8_e5m2, 64, True),
    (torch.bfloat16, torch.float8_e5m2, 64, False),
    (torch.float16, torch.float8_e4m3fn, 64, False),
    (torch.float16, torch.float8_e5m2, 32, False),
])
def test_paged_prefill_gather_scope(monkeypatch, layout, dtype, cache_dtype, page, gather):
    from hcu_vllm_das.attention import paged_attention as pa

    shape = (2, 1, page, 64) if layout == "bhsd" else (2, page, 1, 64)
    query = torch.empty(2, 4, 64, dtype=dtype)
    args = dict(q=query, k=torch.empty(shape, dtype=cache_dtype),
                v=torch.empty(shape, dtype=cache_dtype), out=torch.empty_like(query),
                layout=layout, block_table=object(), max_seqlen_q=2)
    monkeypatch.setattr(pa, "_run_gathered_fallback", lambda vendor, kw: (True, kw["out"]))
    routed, output = pa.run_paged_attention(lambda **kw: (False, kw["out"]), args)
    assert routed is gather and output is args["out"]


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


class _CPUBackedDeviceCache(torch.Tensor):
    """Expose cache placement for dispatch tests without allocating on a GPU."""

    @property
    def device(self):
        return torch.device('cuda:7')


@pytest.mark.parametrize('layout', ['bhsd', 'bshd'])
@pytest.mark.parametrize('arch', ['gfx928', 'gfx936:sramecc+:xnack-', 'gfx92a', 'gfx938', 'gfx946', 'gfx950'])
@pytest.mark.parametrize('dtype,targets', [
    (torch.float8_e5m2, ('gfx928', 'gfx936')),
    (torch.float8_e4m3fn, ('gfx92a', 'gfx938', 'gfx946')),
])
def test_fp8_direct_decode_uses_cache_device_arch(monkeypatch, layout, arch, dtype, targets):
    from hcu_vllm_das.attention import paged_attention

    paged_attention._cache_arch.cache_clear()
    inspected = []

    def properties(device):
        from types import SimpleNamespace
        inspected.append(device)
        return SimpleNamespace(gcnArchName=arch)

    monkeypatch.setattr(torch.cuda, 'get_device_properties', properties)
    shape = (3, 2, 64, 64) if layout == 'bhsd' else (3, 64, 2, 64)
    # Packed K/V pages expose a dense virtual view with doubled page IDs.
    key = torch.empty((6, *shape[1:]), dtype=dtype)[::2]
    key = key.as_subclass(_CPUBackedDeviceCache)
    table = torch.tensor([[2], [1]], dtype=torch.int32)
    kwargs = dict(q=torch.empty(2, 4, 64), k=key, v=key,
                  block_table=table, max_seqlen_q=1, layout=layout)
    calls = []

    def stride(arguments):
        assert arguments is kwargs
        assert arguments['k'] is key and arguments['block_table'] is table
        calls.append('stride')
        return 'stride'

    def vendor(**arguments):
        assert arguments['k'].data_ptr() == key.data_ptr()
        torch.testing.assert_close(arguments['block_table'], table * 2)
        calls.append('vendor')
        return 'vendor'

    monkeypatch.setattr(paged_attention, 'run_stride_aware_paged_attention', stride)
    expected = 'vendor' if arch.split(':')[0] in targets else 'stride'
    assert paged_attention.run_paged_attention(vendor, kwargs) == expected
    assert paged_attention.run_paged_attention(vendor, kwargs) == expected
    assert calls == [expected, expected]
    assert inspected == [torch.device('cuda:7')]
    paged_attention._cache_arch.cache_clear()


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("arch,groups,dim,dtype,expected", [
    ("gfx938", 4, 128, torch.bfloat16, "core"),
    ("gfx938", 8, 128, torch.bfloat16, "native"),
    ("gfx938", 4, 64, torch.bfloat16, "native"),
    ("gfx938", 4, 128, torch.float16, "native"),
    ("gfx92a", 4, 128, torch.bfloat16, "native"),
    ("gfx946", 4, 128, torch.bfloat16, "native"),
])
def test_e4m3_short_decode_admission(monkeypatch, layout, arch, groups, dim, dtype, expected):
    from hcu_vllm_das.attention import paged_attention as pa

    monkeypatch.setattr(pa, "_cache_arch", lambda device: arch)
    monkeypatch.setattr(pa, "run_stride_aware_paged_attention", lambda kw: "core")
    shape = (4, 64) if layout == "bhsd" else (64, 4)
    pages = torch.empty(6, *shape, dim, dtype=torch.float8_e4m3fn).as_subclass(_CPUBackedDeviceCache)
    arguments = dict(q=torch.empty(1, 4 * groups, dim, dtype=dtype), k=pages[::2], v=pages[1::2],
                     block_table=torch.tensor([[1]], dtype=torch.int32),
                     layout=layout, max_seqlen_q=1)
    assert pa.run_paged_attention(lambda **kw: "native", arguments) == expected


@pytest.mark.parametrize('kind', ['cpu', 'bf16', 'page32', 'unequal', 'prefill'])
def test_fp8_dispatch_leaves_other_paths_without_gpu_probe(monkeypatch, kind):
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    def unexpected(*args, **kwargs):
        pytest.fail('this path must not query a GPU or use stride fallback')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', unexpected)
    page = 32 if kind == 'page32' else 64
    dtype = torch.bfloat16 if kind == 'bf16' else torch.float8_e5m2
    key = torch.empty(3, page, 2, 64, dtype=dtype)
    if kind != 'cpu':
        key = key.as_subclass(_CPUBackedDeviceCache)
    value = (torch.empty(3, page, 2, 128, dtype=dtype).as_subclass(_CPUBackedDeviceCache)
             if kind == 'unequal' else key)
    arguments = dict(q=torch.empty(2, 4, 64), k=key, v=value,
                     block_table=torch.zeros(2, 1, dtype=torch.int32),
                     max_seqlen_q=2 if kind == 'prefill' else 1, layout='bshd')
    result = run_paged_attention(lambda **kwargs: kwargs, arguments)
    assert result['k'] is key and result['v'] is value


def test_unsupported_e5m2_lse_preserves_original_views_and_tuple(monkeypatch):
    from types import SimpleNamespace
    from hcu_vllm_das.attention import paged_attention

    paged_attention._cache_arch.cache_clear()
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda device: SimpleNamespace(gcnArchName='gfx938'))
    key = torch.empty(6, 64, 2, 64, dtype=torch.float8_e5m2)[::2]
    key = key.as_subclass(_CPUBackedDeviceCache)
    arguments = dict(q=torch.empty(2, 4, 64), k=key, v=key,
                     block_table=torch.tensor([[2], [1]], dtype=torch.int32),
                     max_seqlen_q=1, layout='bshd', return_softmax_lse=True)
    result = (object(), object(), object())

    def gathered(vendor, kwargs):
        assert kwargs is arguments
        return result

    monkeypatch.setattr(paged_attention, '_run_gathered_fallback', gathered)
    assert paged_attention.run_paged_attention(
        lambda **kwargs: pytest.fail('vendor direct PA must not run'), arguments) is result
    paged_attention._cache_arch.cache_clear()


@pytest.mark.parametrize('output_kind', ['none', 'contiguous', 'strided'])
@pytest.mark.parametrize('query_dtype', [torch.float16, torch.bfloat16])
def test_stride_aware_preserves_requested_output_dtype(monkeypatch, output_kind, query_dtype):
    import sys
    from types import SimpleNamespace
    from hcu_vllm_das.attention.oversized_pa import run_stride_aware_paged_attention

    query = torch.ones(2, 4, 64, dtype=query_dtype)
    key = torch.ones(3, 64, 2, 64).to(torch.float8_e5m2)
    backing = torch.full((2, 8, 64), -9., dtype=torch.float16)
    output = (None if output_kind == 'none' else backing[:, ::2]
              if output_kind == 'strided' else torch.empty(query.shape, dtype=torch.float16))
    expected_dtype = query_dtype if output is None else output.dtype

    def unified(**kwargs):
        assert kwargs['q'].dtype == query_dtype
        assert kwargs['out'].dtype == expected_dtype
        kwargs['out'].fill_(7)

    monkeypatch.setitem(sys.modules, 'vllm.v1.attention.ops.triton_unified_attention',
                        SimpleNamespace(unified_attention=unified))
    arguments = dict(q=query, k=key, v=key, out=output,
                     cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
                     seqused_k=torch.tensor([64, 64], dtype=torch.int32),
                     max_seqlen_q=1, max_seqlen_k=64,
                     block_table=torch.tensor([[0], [1]], dtype=torch.int32))
    result = run_stride_aware_paged_attention(arguments)
    assert result.dtype == expected_dtype and bool((result == 7).all())
    if output is not None:
        assert result is output
    if output_kind == 'strided':
        assert bool((backing[:, 1::2] == -9).all())


def test_e5m2_page_validation_precedes_arch_admission(monkeypatch):
    from hcu_vllm_das.attention.paged_attention import run_paged_attention

    def unexpected(*args, **kwargs):
        pytest.fail('invalid pages must fail before GPU discovery or execution')

    monkeypatch.setattr(torch.cuda, 'get_device_properties', unexpected)
    key = torch.empty(6, 64, 2, 64, dtype=torch.float8_e5m2)[::2]
    value = torch.empty(9, 64, 2, 64, dtype=torch.float8_e5m2)[::3]
    kwargs = dict(q=torch.empty(2, 4, 64), k=key.as_subclass(_CPUBackedDeviceCache),
                  v=value.as_subclass(_CPUBackedDeviceCache),
                  block_table=torch.zeros(2, 1, dtype=torch.int32),
                  max_seqlen_q=1, layout='bshd')
    with pytest.raises(ValueError, match='same page stride'):
        run_paged_attention(unexpected, kwargs)
