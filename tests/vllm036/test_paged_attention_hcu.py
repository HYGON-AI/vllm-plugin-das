"""Native writer/strict PA numerics with changed-input Graph replay."""

import os
from types import SimpleNamespace

import pytest
import torch
from test_flash_attention_hcu import _make_impl, _make_packed_cache, _reference_attention

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(
    os.getenv("VLLM036_HCU_TEST") != "1", reason="requires prepared HCU runtime")]


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("cache_dtype", ("auto", "fp8_e4m3", "fp8_e5m2"))
@pytest.mark.parametrize("kvheads", (1, 4))
@pytest.mark.parametrize("dim", (64, 256))
@pytest.mark.parametrize("padding", (0, 64))
@torch.inference_mode()
def test_native_packed_decode_writer_strides_and_graph(
    layout, cache_dtype, kvheads, dim, padding, query_dtype=torch.bfloat16,
):
    import vllm._C_stable_libtorch  # noqa: F401

    torch.manual_seed(947)
    batch, blocks, page, capacity, heads = 2, 6, 64, 192, 6 * kvheads
    dtype = query_dtype
    storage_dtype = dtype if cache_dtype == "auto" else torch.uint8
    page_elements = kvheads * page * 2 * dim
    # Official allocator offsets are aligned. Keep a nonzero aligned offset:
    # the vendor's vectorized FP8 PA loads fault for byte-offset 13.
    offset = 64
    block_stride = page_elements + padding
    backing = torch.zeros(offset + blocks * block_stride + 17,
                          device="cuda", dtype=storage_dtype)
    inner = ((page * 2 * dim, 2 * dim, 1) if layout == "LBHNC"
             else (2 * dim, kvheads * 2 * dim, 1))
    packed = torch.as_strided(backing, (blocks, kvheads, page, 2 * dim),
                              (block_stride, *inner), offset)
    impl = _make_impl(layout, dim)
    impl.kv_cache_dtype = cache_dtype
    k, v = impl._get_kv_cache_views(packed)
    query = torch.randn(batch, 2 * heads, dim, device="cuda", dtype=dtype)[:, ::2]
    output_backing = torch.full_like(query.repeat_interleave(2, 1), 99)
    output = output_backing[:, ::2]
    table = torch.zeros(batch, 6, device="cuda", dtype=torch.int32)[:, ::2]
    lens = torch.zeros(2 * batch, device="cuda", dtype=torch.int32)[::2]
    cuq = torch.arange(2 * (batch + 1), device="cuda", dtype=torch.int32)[::2]
    cuq.copy_(torch.arange(batch + 1, device="cuda", dtype=torch.int32))
    slots = torch.empty(batch * capacity, device="cuda", dtype=torch.long)
    keys = torch.randn(batch * capacity, kvheads, dim, device="cuda", dtype=dtype)
    values = torch.randn_like(keys)
    ks = torch.ones((), device="cuda", dtype=torch.float32)
    vs = torch.ones_like(ks)
    layer = SimpleNamespace(_k_scale=ks, _v_scale=vs)
    fp8 = {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}

    def produce(wave):
        lengths = ([77, 129], [130, 65], [64, 191])[wave]
        lens.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        table.copy_(torch.arange(blocks, device="cuda", dtype=torch.int32)
                    .roll(wave).reshape(batch, 3))
        positions = torch.arange(capacity, device="cuda")
        slots.copy_((table[:, positions // page].long() * page + positions % page).flatten())
        ks.fill_((1., .5, 2.)[wave]); vs.fill_((1., 2., .5)[wave])
        if wave:
            query.copy_(torch.randn_like(query)); keys.copy_(torch.randn_like(keys))
            values.copy_(torch.randn_like(values))
        ek, ev = keys, values
        if cache_dtype != "auto":
            ek = (keys.float() / ks).to(fp8[cache_dtype]).to(dtype) * ks
            ev = (values.float() / vs).to(fp8[cache_dtype]).to(dtype) * vs
        return torch.cat([_reference_attention(query[b:b+1],
            ek.reshape(batch, capacity, kvheads, dim)[b, :n],
            ev.reshape(batch, capacity, kvheads, dim)[b, :n])
            for b, n in enumerate(lengths)])

    def run():
        impl.do_kv_cache_update(layer, keys, values, packed, slots)
        extra = {} if cache_dtype == "auto" else {
            "k_descale": ks.expand(batch, kvheads), "v_descale": vs.expand(batch, kvheads)}
        result = impl._run_flash_attention(q=query, k=k, v=v, out=output,
            cu_seqlens_q=cuq, seqused_k=lens, max_seqlen_q=1,
            max_seqlen_k=capacity, block_table=table, causal=True,
            softmax_scale=dim**-.5, **extra)
        assert result.data_ptr() == output.data_ptr()

    expected = produce(0)
    for _ in range(3): run()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected, atol=3e-2, rtol=3e-2)
    addresses = [t.data_ptr() for t in (packed, query, output, table, lens, cuq, ks, vs)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): run()
    previous = output.clone()
    for wave in (1, 2):
        expected = produce(wave)
        graph.replay(); torch.cuda.synchronize()
        observed = output.clone()
        run(); torch.cuda.synchronize()
        torch.testing.assert_close(observed, output, atol=0, rtol=0)
        torch.testing.assert_close(output, expected, atol=3e-2, rtol=3e-2)
        assert not torch.equal(output, previous)
        assert bool((output_backing[:, 1::2] == 99).all())
        assert bool((backing[:offset] == 0).all()) and bool((backing[-17:] == 0).all())
        assert addresses == [t.data_ptr() for t in (packed, query, output, table, lens, cuq, ks, vs)]
        previous = observed


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("heads,kvheads", ((32, 8), (16, 4), (8, 2)))
@pytest.mark.parametrize("batch", (1, 2))
@torch.inference_mode()
def test_fp8_gqa4_short_decode_graph(monkeypatch, layout, heads, kvheads, batch):
    """One live decode token per request, with independent prefixes on every replay."""
    import vllm._C_stable_libtorch  # noqa: F401
    from hcu_vllm_das.attention import flash_attn, paged_attention

    device = torch.device("cuda")
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    # Keep the expected format independent of the production routing table.
    if arch in ("gfx928", "gfx936"):
        cache_dtype, fp8 = "fp8_e5m2", torch.float8_e5m2
    elif arch in ("gfx92a", "gfx938", "gfx946"):
        cache_dtype, fp8 = "fp8_e4m3", torch.float8_e4m3fn
    else:
        pytest.fail(f"unqualified native FP8 PA architecture: {arch}")
    page, dim = 64, 128
    packed = _make_packed_cache(
        layout_name=layout, num_blocks=3 * batch, num_heads=kvheads, block_size=page,
        head_size=dim, device=device, dtype=torch.uint8, block_padding=0,
    )
    impl = _make_impl(layout, dim)
    impl.kv_cache_dtype = cache_dtype
    impl.num_heads, impl.num_kv_heads = heads, kvheads
    impl.scale, impl.alibi_slopes, impl.logits_soft_cap = dim ** -0.5, None, 0.0
    k, v = impl._get_kv_cache_views(packed)
    wk, wv = impl._get_kv_cache_write_views(packed)
    vendor = flash_attn._vendor_varlen_func()
    core = paged_attention.run_stride_aware_paged_attention
    calls = []

    def stride(kw):
        assert arch == "gfx938"
        assert paged_attention._unsupported_fp8_direct_decode(kw)
        assert kw["q"].shape == (batch, heads, dim) and kw["max_seqlen_q"] == 1
        assert kw["layout"] == ("bhsd" if layout == "LBHNC" else "bshd")
        assert kw["block_table"].data_ptr() == table.data_ptr()
        for name, view in (("k", k), ("v", v)):
            assert kw[name].dtype == fp8 and kw[name].stride() == view.stride()
            assert kw[name].data_ptr() == view.data_ptr()
            remapped, ratio = paged_attention._page_view(kw[name])
            assert ratio == 2 and not paged_attention.exceeds_vendor_int32_span(remapped)
        calls.append(torch.cuda.is_current_stream_capturing())
        return core(kw)

    def native(**kw):
        # A gathered varlen or stride-aware fallback must not qualify direct PA.
        assert arch != "gfx938"
        assert not paged_attention._unsupported_fp8_direct_decode(kw)
        assert kw["q"].shape == (batch, heads, dim)
        assert kw["max_seqlen_q"] == 1 and kw["block_table"] is not None
        assert kw["layout"] == ("bhsd" if layout == "LBHNC" else "bshd")
        for name, view in (("k", k), ("v", v)):
            assert kw[name].dtype == fp8 and kw[name].is_contiguous()
            assert kw[name].data_ptr() == view.data_ptr()
        calls.append(torch.cuda.is_current_stream_capturing())
        return vendor(**kw)

    monkeypatch.setattr(flash_attn, "_vendor_varlen_func", lambda: native)
    monkeypatch.setattr(paged_attention, "run_stride_aware_paged_attention", stride)
    rng = torch.Generator(device=device).manual_seed(79)
    # Exercise forward's num_actual_tokens slicing with one graph padding row.
    query = torch.zeros((batch + 1, heads, dim), device=device, dtype=torch.bfloat16)
    output = torch.full_like(query, 99)
    key = torch.empty((batch, kvheads, dim), device=device, dtype=query.dtype)
    value = torch.empty_like(key)
    slot = torch.empty(batch, device=device, dtype=torch.long)
    table = torch.empty((batch, 2), device=device, dtype=torch.int32)
    lens = torch.empty(batch, device=device, dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=batch, query_start_loc=torch.arange(batch + 1, device=device, dtype=torch.int32),
        max_query_len=1, seq_lens=lens, max_seq_len=2 * page, block_table=table, causal=True,
        mm_prefix_query_range_tensor=None, rswa_prefix_lens=None, dcp_context_kv_lens=None,
    )
    ks = torch.ones((), device=device, dtype=torch.float32)
    vs = torch.ones_like(ks)
    layer = SimpleNamespace(_k_scale=ks, _v_scale=vs)

    def prepare(length, pages, scale):
        packed.zero_()
        query[:batch].normal_(generator=rng)
        ks.fill_(scale)
        vs.fill_(1 / scale)
        expected = []
        for b, n in enumerate((length, 2 * page - length)[:batch]):
            # The second request crosses the page boundary in the opposite direction.
            table[b].copy_(torch.tensor(pages, device=device, dtype=torch.int32) + 3 * b)
            lens[b].fill_(n)
            keys = torch.randn(n, kvheads, dim, device=device, dtype=query.dtype, generator=rng)
            values = torch.randn(keys.shape, device=device, dtype=query.dtype, generator=rng)
            pos = torch.arange(n, device=device)
            slots = table[b, pos // page].long() * page + pos % page
            impl.do_kv_cache_update(layer, keys[:-1], values[:-1], packed, slots[:-1])
            key[b].copy_(keys[-1])
            value[b].copy_(values[-1])
            slot[b].copy_(slots[-1])
            expected.append((slots, (keys.float() / ks).to(fp8), (values.float() / vs).to(fp8)))
        return expected

    def run():
        impl.do_kv_cache_update(layer, key, value, packed, slot)
        result = impl.forward(layer, query, key, value, packed, metadata, output)
        assert result.data_ptr() == output.data_ptr()

    def check(requests):
        for b, (slots, quant_k, quant_v) in enumerate(requests):
            for cache, expected in ((wk, quant_k), (wv, quant_v)):
                actual = cache[slots // page, slots % page]
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            reference = _reference_attention(
                query[b:b+1].float(), quant_k.float() * ks, quant_v.float() * vs,
            )
            torch.testing.assert_close(output[b:b+1].float(), reference, atol=0.025, rtol=0.025)
        assert bool((output[batch:] == 99).all())

    initial = prepare(6, (2, 1), 1.)
    for _ in range(3):
        run()
    check(initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    assert calls == [False, False, False, True]
    for args in ((9, (1, 0), .5), (65, (0, 2), 2.), (7, (2, 0), 1.)):
        expected = prepare(*args)
        graph.replay()
        check(expected)
        observed = output.clone()
        run()
        torch.testing.assert_close(observed, output, atol=0, rtol=0)


@pytest.mark.kv_e5m2
@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
@pytest.mark.parametrize("nq,lengths", [(5, (5,)), (1, (6, 7, 8))])
@torch.inference_mode()
def test_e5m2_gqa4_live_vs_capture_bound(monkeypatch, layout, nq, lengths):
    """Compare short prefill and decode with the same cache and a 16K graph bound."""
    import vllm._C_stable_libtorch  # noqa: F401
    from hcu_vllm_das.attention import flash_attn

    device = torch.device("cuda")
    assert torch.version.hip and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in (
        "gfx928", "gfx936",
    )
    page, limit, heads, kvheads, dim = 64, 16384, 16, 4, 128
    blocks = limit // page
    impl = _make_impl(layout, dim)
    impl.kv_cache_dtype = "fp8_e5m2"
    impl.model_config = SimpleNamespace(max_model_len=limit)
    impl.num_heads, impl.num_kv_heads = heads, kvheads
    impl.scale, impl.alibi_slopes, impl.logits_soft_cap = dim ** -0.5, None, 0.0
    packed = _make_packed_cache(
        layout_name=layout, num_blocks=blocks, num_heads=kvheads, block_size=page,
        head_size=dim, device=device, dtype=torch.uint8,
    )
    wk, wv = impl._get_kv_cache_write_views(packed)
    table = torch.zeros((1, blocks), device=device, dtype=torch.int32)
    lens = torch.empty(1, device=device, dtype=torch.int32)
    meta = SimpleNamespace(
        num_actual_tokens=nq, query_start_loc=torch.tensor([0, nq], device=device, dtype=torch.int32),
        max_query_len=nq, seq_lens=lens, block_table=table, causal=True,
        mm_prefix_query_range_tensor=None, rswa_prefix_lens=None, dcp_context_kv_lens=None,
    )
    one = torch.ones((), device=device, dtype=torch.float32)
    layer = SimpleNamespace(_k_scale=one, _v_scale=one)
    query = torch.empty(nq, heads, dim, device=device, dtype=torch.bfloat16)
    key = torch.empty(nq, kvheads, dim, device=device, dtype=query.dtype)
    value, output = torch.empty_like(key), torch.empty_like(query)
    vendor = flash_attn._vendor_varlen_func()
    calls = []

    def native(**kw):
        assert kw["layout"] == ("bhsd" if layout == "LBHNC" else "bshd")
        assert kw["block_table"].shape == table.shape
        for name, cache in (("k", wk), ("v", wv)):
            assert kw[name].dtype == torch.float8_e5m2 and kw[name].data_ptr() == cache.data_ptr()
        calls.append((torch.cuda.is_current_stream_capturing(), kw["max_seqlen_q"], kw["max_seqlen_k"]))
        return vendor(**kw)

    monkeypatch.setattr(flash_attn, "_vendor_varlen_func", lambda: native)

    def run(bound):
        calls.clear()
        meta.max_seq_len = bound
        result = impl.forward(layer, query, key, value, packed, meta, output)
        assert result.data_ptr() == output.data_ptr()
        # Rectangular short prefill uses a raised Q bound to avoid the MTP tile.
        assert calls == [(torch.cuda.is_current_stream_capturing(), 6 if nq == 5 else 1, bound)]

    rng = torch.Generator(device=device).manual_seed(1485)
    graph = torch.cuda.CUDAGraph()
    for block in (3, blocks - 1, 1):
        queries = torch.randn(8, heads, dim, device=device, dtype=query.dtype, generator=rng)
        keys, values = [torch.randn(8, kvheads, dim, device=device, dtype=query.dtype, generator=rng)
                        for _ in range(2)]
        for length in lengths:
            table[0, 0] = block
            lens.fill_(length)
            for target, source in ((query, queries), (key, keys), (value, values)):
                target.copy_(source[length - nq:length])
            packed.zero_()
            slots = block * page + torch.arange(length, device=device)
            impl.do_kv_cache_update(layer, keys[:length], values[:length], packed, slots)
            k, v = (x[:length].to(torch.float8_e5m2) for x in (keys, values))
            for cache, expected in ((wk, k), (wv, v)):
                assert torch.equal(cache[block, :length].view(torch.uint8), expected.view(torch.uint8))
            if block == 3 and length == lengths[0]:
                for _ in range(3):
                    run(length)
                    run(limit)
                with torch.cuda.graph(graph):
                    run(limit)
                assert calls[0][0]

            reference = _reference_attention(query.float(), k.float(), v.float())
            inputs = (query, packed, table, lens)
            saved = [x.clone() for x in inputs]
            for bound in (length, limit, None):
                output.fill_(float("nan"))
                if bound is None:
                    graph.replay()
                else:
                    run(bound)
                assert all(torch.equal(x, y) for x, y in zip(inputs, saved))
                if bound == length:
                    live = output.clone()
                    torch.testing.assert_close(live.float(), reference, atol=0.025, rtol=0.025)
                else:
                    torch.testing.assert_close(output, live, atol=0, rtol=0)


@pytest.mark.parametrize('layout', ['LBHNC', 'LBNHC'])
@pytest.mark.parametrize('cache_dtype', ['fp8_e4m3', 'fp8_e5m2'])
@pytest.mark.parametrize('padding', [0, 64])
def test_forced_oversized_decode_numerics_and_graph(monkeypatch, layout, cache_dtype, padding):
    """Qualify the fallback with small buffers and a forced byte-span limit."""
    from hcu_vllm_das.attention import oversized_pa, paged_attention

    calls = []
    original = paged_attention.run_stride_aware_paged_attention

    def stride_aware(arguments):
        calls.append(True)
        return original(arguments)

    monkeypatch.setattr(oversized_pa, '_INT32_MAX', 1)
    monkeypatch.setattr(paged_attention, 'run_stride_aware_paged_attention', stride_aware)
    test_native_packed_decode_writer_strides_and_graph(
        layout, cache_dtype, 1, 64, padding,
    )
    assert calls, 'the oversized stride-aware branch must actually execute'


@pytest.mark.parametrize('layout', ['LBHNC', 'LBNHC'])
@pytest.mark.parametrize('padding', [0, 64])
def test_e5m2_fp16_strided_output_graph(monkeypatch, layout, padding):
    from hcu_vllm_das.attention import oversized_pa
    from vllm.v1.attention.ops import triton_unified_attention

    original = triton_unified_attention.unified_attention
    calls = []

    def checked(**arguments):
        assert arguments['q'].dtype == torch.float16
        assert arguments['out'].dtype == torch.float16
        calls.append(True)
        return original(**arguments)

    monkeypatch.setattr(triton_unified_attention, 'unified_attention', checked)
    # Exercise the shared consumer on architectures with native E5M2 PA too.
    monkeypatch.setattr(oversized_pa, '_INT32_MAX', 1)
    test_native_packed_decode_writer_strides_and_graph(
        layout, 'fp8_e5m2', 1, 64, padding, query_dtype=torch.float16,
    )
    assert calls


@torch.inference_mode()
def test_e5m2_fp16_without_output_graph():
    from hcu_vllm_das.attention.oversized_pa import run_stride_aware_paged_attention

    torch.manual_seed(948)
    query = torch.randn(2, 4, 64, device='cuda', dtype=torch.float16)
    key = torch.randn(2, 64, 1, 64, device='cuda').to(torch.float8_e5m2)
    value = torch.randn_like(key.to(torch.float16)).to(torch.float8_e5m2)
    ks = torch.tensor([0.25], device='cuda', dtype=torch.float32)
    vs = torch.tensor([0.5], device='cuda', dtype=torch.float32)
    arguments = dict(
        q=query, k=key, v=value, max_seqlen_q=1, max_seqlen_k=64,
        cu_seqlens_q=torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32),
        seqused_k=torch.tensor([17, 62], device='cuda', dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], device='cuda', dtype=torch.int32),
        causal=True, k_descale=ks, v_descale=vs,
    )

    def reference():
        return torch.cat([
            _reference_attention(
                query[b:b + 1], key[b, :n].to(torch.float16) * ks,
                value[b, :n].to(torch.float16) * vs,
            ) for b, n in enumerate((17, 62))
        ])

    for _ in range(3):
        run_stride_aware_paged_attention(arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_stride_aware_paged_attention(arguments)
    address = output.data_ptr()
    for scale in (1., 2.):
        query.copy_(torch.randn_like(query))
        ks.fill_(0.25 * scale)
        vs.fill_(0.5 / scale)
        graph.replay()
        torch.cuda.synchronize()
        observed = output.clone()
        eager = run_stride_aware_paged_attention(arguments)
        assert output.dtype == eager.dtype == torch.float16
        assert output.data_ptr() == address
        torch.testing.assert_close(observed, eager, atol=0, rtol=0)
        torch.testing.assert_close(output, reference(), atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_e5m2_gathered_lse_graph(monkeypatch, dtype):
    from hcu_vllm_das.attention import oversized_pa

    # Qualify the existing LSE consumer even on native-E5M2 architectures.
    monkeypatch.setattr(oversized_pa, '_INT32_MAX', 1)
    torch.manual_seed(949)
    query = torch.randn(2, 4, 64, device='cuda', dtype=dtype)
    key = torch.randn(2, 64, 1, 64, device='cuda').to(torch.float8_e5m2)
    value = torch.randn_like(key.to(dtype)).to(torch.float8_e5m2)
    output = torch.empty_like(query)
    ks = torch.tensor([0.25], device='cuda', dtype=torch.float32)
    vs = torch.tensor([0.5], device='cuda', dtype=torch.float32)
    lengths = torch.tensor([17, 62], device='cuda', dtype=torch.int32)
    impl = _make_impl('LBNHC', 64)
    impl.kv_cache_dtype = 'fp8_e5m2'
    arguments = dict(
        q=query, k=key, v=value, out=output, max_seqlen_q=1, max_seqlen_k=64,
        cu_seqlens_q=torch.tensor([0, 1, 2], device='cuda', dtype=torch.int32),
        seqused_k=lengths,
        block_table=torch.tensor([[0], [1]], device='cuda', dtype=torch.int32),
        causal=True, k_descale=ks.expand(2, 1), v_descale=vs.expand(2, 1),
        return_softmax_lse=True,
    )

    def run():
        result = impl._run_flash_attention(**arguments)
        assert isinstance(result, tuple) and len(result) == 3
        assert result[0].data_ptr() == output.data_ptr()
        assert result[1].shape == (4, 2)
        return result

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for factor in (1., 2.):
        query.copy_(torch.randn_like(query))
        lengths.copy_(torch.tensor([17, 62] if factor == 1 else [31, 43],
                                   device='cuda', dtype=torch.int32))
        ks.fill_(0.25 * factor)
        vs.fill_(0.5 / factor)
        graph.replay()
        torch.cuda.synchronize()
        observed = (captured[0].clone(), captured[1].clone())
        eager = run()
        torch.testing.assert_close(observed[0], eager[0], atol=0, rtol=0)
        torch.testing.assert_close(observed[1], eager[1], atol=0, rtol=0)
        expected_output, expected_lse = [], []
        for b, length in enumerate((17, 62) if factor == 1 else (31, 43)):
            k = key[b, :length].to(dtype) * ks
            v = value[b, :length].to(dtype) * vs
            expected_output.append(_reference_attention(query[b:b + 1], k, v))
            scores = torch.einsum('qhd,khd->qhk', query[b:b + 1].float(),
                                  k.repeat_interleave(4, dim=1).float()) * (64 ** -0.5)
            expected_lse.append(torch.logsumexp(scores, dim=-1).transpose(0, 1))
        torch.testing.assert_close(observed[0], torch.cat(expected_output), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(observed[1], torch.cat(expected_lse, dim=1), atol=1e-2, rtol=1e-2)
