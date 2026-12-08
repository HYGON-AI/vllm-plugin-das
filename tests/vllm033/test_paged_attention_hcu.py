"""Native writer/strict PA numerics with changed-input Graph replay."""

import os
from types import SimpleNamespace

import pytest
import torch
from test_flash_attention_hcu import _make_impl, _reference_attention

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(
    os.getenv("VLLM033_HCU_TEST") != "1", reason="requires prepared HCU runtime")]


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
