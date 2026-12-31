"""Portable E4M3 admission, native-writer and prefill composition contracts."""

from types import ModuleType
import sys

import pytest
import torch

from test_flash_attention import load_flash_attention, make_impl


@pytest.mark.parametrize("layout", ("bhsd", "bshd"))
@pytest.mark.parametrize("dim", (64, 256))
@pytest.mark.parametrize("kvheads", (1, 4))
def test_decode_keeps_native_pa_except_unqualified_d256_kv4(monkeypatch, layout, dim, kvheads):
    from hcu_vllm_das.attention import e4m3_attention, e5m2_scales

    monkeypatch.setattr(e5m2_scales, "run_e5m2_attention", lambda execute, kw: execute(**kw))
    monkeypatch.setattr(e4m3_attention, "_prefill", lambda vendor, kw: "bounded-varlen")
    shape = (2, kvheads, 64, dim) if layout == "bhsd" else (2, 64, kvheads, dim)
    kw = dict(k=torch.empty(shape, dtype=torch.uint8), layout=layout,
              block_table=object(), max_seqlen_q=1)
    result = e4m3_attention.run_e4m3_attention(lambda **kw: "native-pa", kw)
    assert result == ("bounded-varlen" if dim == 256 and kvheads == 4 else "native-pa")


@pytest.mark.parametrize("layout", ("bhsd", "bshd"))
@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize("entry", ("helper", "flash"))
@pytest.mark.parametrize("out_argument", ({}, {"out": None}))
def test_d256_kv4_decode_allocates_omitted_output(
    monkeypatch, layout, chunked, entry, out_argument
):
    from hcu_vllm_das.attention import e4m3_attention as attention
    # Import the real scale adapter before installing Core's portable seams.
    from hcu_vllm_das.attention import e5m2_scales  # noqa: F401

    native = ModuleType("vllm._custom_ops")
    def gather(source, target, table, cumulative, batch):
        for b in range(batch):
            start, end = cumulative[b:b + 2].tolist()
            target[start:end].copy_(source[table[b, 0], :end - start])
    native.cp_gather_cache = gather
    key = torch.full((3, 64, 4, 256), 1., dtype=torch.float8_e4m3fn)
    value = torch.full_like(key, 2.)
    if layout == "bhsd":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    query = torch.ones(3, 16, 256, dtype=torch.bfloat16)[:, ::2]
    calls = []
    def vendor(**kw):
        assert "block_table" not in kw and "layout" not in kw
        assert kw["out"].is_contiguous()
        assert kw["out"].shape == kw["q"].shape
        assert kw["out"].dtype == query.dtype
        assert kw["out"].device == query.device
        assert kw["k"].dtype == kw["v"].dtype == query.dtype
        calls.append(kw["cu_seqlens_q"].tolist())
        kw["out"].copy_(kw["q"] + 2)
        return kw["out"]
    monkeypatch.setattr(attention, "_PREFILL_SCRATCH_TARGET_BYTES",
                        (1 if chunked else 3) * 256 * 4 * 256 * 6)
    arguments = dict(q=query, k=key, v=value, cu_seqlens_q=torch.arange(4, dtype=torch.int32),
        seqused_k=torch.tensor([1, 2, 3], dtype=torch.int32),
        max_seqlen_q=1, max_seqlen_k=3,
        block_table=torch.arange(3, dtype=torch.int32)[:, None], **out_argument)
    if entry == "flash":
        flash = load_flash_attention(monkeypatch,
            kv_cache_layout="LBHNC" if layout == "bhsd" else "LBNHC")
        impl = make_impl(flash, kv_cache_dtype="fp8_e4m3")
        monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: vendor)
        run = impl._run_flash_attention
    else:
        run = lambda **kw: attention.run_e4m3_attention(vendor, dict(kw, layout=layout))
    monkeypatch.setitem(sys.modules, native.__name__, native)
    result = run(**arguments)
    assert len(calls) == (3 if chunked else 1)
    assert result.is_contiguous()
    torch.testing.assert_close(result, query + 2, atol=0, rtol=0)
    assert arguments.get("out") is None
    assert ("out" in arguments) == ("out" in out_argument)


@pytest.mark.parametrize("layout", ("LBHNC", "LBNHC"))
def test_e4m3_reader_preserves_bytes_query_and_layout(monkeypatch, layout):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    impl = make_impl(flash, kv_cache_dtype="fp8_e4m3")
    calls = []
    adapter = ModuleType("hcu_vllm_das.attention.e4m3_attention")
    adapter.run_e4m3_attention = lambda vendor, kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setattr(flash, "_vendor_varlen_func", lambda: object())
    key = torch.arange(128, dtype=torch.uint8).reshape(1, 1, 2, 64)
    query = torch.randn(1, 2, 64, dtype=torch.bfloat16)
    impl._run_flash_attention(q=query, k=key, v=key, max_seqlen_q=1)
    assert calls[0]["q"] is query
    assert calls[0]["k"].dtype == torch.float8_e4m3fn
    assert calls[0]["k"].data_ptr() == key.data_ptr()
    assert torch.equal(calls[0]["k"].view(torch.uint8), key)
    assert calls[0]["layout"] == ("bhsd" if layout == "LBHNC" else "bshd")
    assert not flash.HcuFlashAttentionBackend.supports_kv_cache_dtype("fp8_e4m3fnuz")
    assert not flash.HcuFlashAttentionBackend.supports_kv_cache_dtype("fp8")


@pytest.mark.parametrize("layout", ("bhsd", "bshd"))
@pytest.mark.parametrize("wants_lse", (False, True))
def test_prefill_uses_core_byte_gather_then_explicit_conversion(monkeypatch, layout, wants_lse):
    # Import before a separate test's Core seams are installed.
    from hcu_vllm_das.attention.e4m3_attention import _prefill

    native = ModuleType("vllm._custom_ops")
    gathers = []
    def gather(source, target, table, cumulative, batch):
        gathers.append((source.dtype, target.dtype, cumulative.tolist()))
        for seq in range(batch):
            start, end = cumulative[seq:seq + 2].tolist()
            for token in range(end - start):
                target[start + token].copy_(source[table[seq, token // 64], token % 64])
    native.cp_gather_cache = gather
    monkeypatch.setitem(sys.modules, native.__name__, native)
    key = (torch.arange(2 * 64 * 2 * 64).reshape(2, 64, 2, 64).float() % 15).to(torch.float8_e4m3fn)
    if layout == "bhsd":
        key = key.transpose(1, 2)
    query = torch.randn(3, 4, 64, dtype=torch.bfloat16)
    output = torch.empty_like(query)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    table = torch.tensor([[1], [0]], dtype=torch.int32)
    def vendor(**kwargs):
        assert kwargs["q"] is query
        assert "block_table" not in kwargs and "layout" not in kwargs
        assert kwargs["k"].dtype == query.dtype
        assert kwargs["cu_seqlens_k"].tolist() == [0, 3, 5]
        # The final sequence's rounded tile must also be initialized. A
        # masked NaN in V can still propagate through the vendor's PV tile.
        assert kwargs["k"].shape[0] >= 3 + 256
        assert not bool(kwargs["k"][5:].count_nonzero())
        assert not bool(kwargs["v"][5:].count_nonzero())
        expected_key = key.transpose(1, 2) if layout == "bhsd" else key
        expected = torch.cat((expected_key[1, :3].float(), expected_key[0, :2].float()))
        torch.testing.assert_close(kwargs["k"][:5].float(), expected, atol=0, rtol=0)
        result = torch.full_like(query, 7)
        return (result, "lse", "aux") if kwargs.get("return_attn_probs") else result
    result = _prefill(vendor, dict(q=query, k=key, v=key, out=output, layout=layout,
        cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
        seqused_k=lengths, max_seqlen_k=3, block_table=table,
        return_softmax_lse=wants_lse))
    assert len(gathers) == 4
    assert all(a == b == torch.float8_e4m3fn and c == [0, 3, 5] for a, b, c in gathers)
    assert (result[0] if wants_lse else result) is output
    assert bool((output == 7).all())
    if wants_lse:
        assert result[1:] == ("lse", "aux")


def test_mixed_long_context_workspace_does_not_expand_every_sequence(monkeypatch):
    """Exercise the reported 48-GiB shape without allocating device memory."""
    from hcu_vllm_das.attention.e4m3_attention import _prefill

    native = ModuleType("vllm._custom_ops")
    capacities = []
    native.cp_gather_cache = lambda source, target, table, cumulative, batch: capacities.append(target.shape[0])
    monkeypatch.setitem(sys.modules, native.__name__, native)
    key = torch.empty((512, 64, 8, 128), device="meta", dtype=torch.float8_e4m3fn)
    q = torch.empty((257, 32, 128), device="meta", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    result = _prefill(lambda **kw: kw["out"], dict(q=q, k=key, v=key, out=out,
        layout="bshd", cu_seqlens_q=torch.empty(257, device="meta", dtype=torch.int32),
        seqused_k=torch.empty(256, device="meta", dtype=torch.int32),
        max_seqlen_q=2, max_seqlen_k=32768,
        block_table=torch.empty((256, 512), device="meta", dtype=torch.int32)))
    assert result is out
    assert capacities and max(capacities) <= 32768
    # Two FP8 gathers plus two BF16 conversions: at most one context here.
    assert max(capacities) * 8 * 128 * 6 <= 192 * 1024**2


@pytest.mark.parametrize("wants_lse", (False, True))
@pytest.mark.parametrize("group_size", (1, 2))
def test_chunked_queries_and_lse_keep_empty_rows_and_padding(monkeypatch, wants_lse, group_size):
    from hcu_vllm_das.attention import e4m3_attention as attention

    monkeypatch.setattr(attention, "_PREFILL_SCRATCH_TARGET_BYTES", group_size * 256 * 4 * 6)
    native = ModuleType("vllm._custom_ops")
    def gather(source, target, table, cumulative, batch):
        for b in range(batch):
            start, end = cumulative[b:b + 2].tolist()
            target[start:end].copy_(source[table[b, 0], :end - start])
    native.cp_gather_cache = gather
    monkeypatch.setitem(sys.modules, native.__name__, native)
    key = (torch.arange(3 * 64 * 4).reshape(3, 64, 1, 4).float() % 13).to(torch.float8_e4m3fn)
    value = (key.float() * .5).to(torch.float8_e4m3fn)
    q = torch.randn(5, 2, 4, dtype=torch.bfloat16)
    output = torch.empty_like(q)
    def reference(query, k, v):
        scores = torch.einsum("qhd,khd->hqk", query.float(), k.float().expand(-1, 2, -1)) * .5
        q_positions = k.shape[0] - query.shape[0] + torch.arange(query.shape[0])
        scores.masked_fill_(torch.arange(k.shape[0])[None, :] > q_positions[:, None], -torch.inf)
        return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float().expand(-1, 2, -1)), scores.logsumexp(-1)
    calls = []
    def vendor(**kw):
        calls.append(kw["cu_seqlens_q"].tolist())
        out = torch.full_like(kw["q"], torch.nan)
        lse = torch.full((2, kw["q"].shape[0]), torch.nan)
        assert kw["cu_seqlens_q"][0] == 0
        for b in range(len(kw["cu_seqlens_q"]) - 1):
            qs, qe = kw["cu_seqlens_q"][b:b + 2].tolist()
            ks, ke = kw["cu_seqlens_k"][b:b + 2].tolist()
            if qe > qs:
                y, normalizer = reference(kw["q"][qs:qe], kw["k"][ks:ke], kw["v"][ks:ke])
                out[qs:qe].copy_(y)
                lse[:, qs:qe].copy_(normalizer)
        return (out, lse, torch.empty(0)) if kw.get("return_attn_probs") else out
    for counts, lengths in [([1, 3, 0], [2, 4, 1]), ([2, 0, 2], [3, 1, 3])]:
        cuq = torch.tensor([0, counts[0], counts[0] + counts[1], sum(counts)], dtype=torch.int32)
        output.fill_(-99)
        result = attention._prefill(vendor, dict(q=q, k=key, v=value, out=output,
            layout="bshd", cu_seqlens_q=cuq,
            seqused_k=torch.tensor(lengths, dtype=torch.int32), max_seqlen_q=3,
            max_seqlen_k=4, block_table=torch.arange(3, dtype=torch.int32)[:, None],
            return_softmax_lse=wants_lse))
        assert (result[0] if wants_lse else result) is output
        for b, count in enumerate(counts):
            if count:
                start, end = cuq[b:b + 2].tolist()
                expected, normalizer = reference(q[start:end], key[b, :lengths[b]], value[b, :lengths[b]])
                torch.testing.assert_close(output[start:end], expected.to(q.dtype), atol=0, rtol=0)
                if wants_lse:
                    torch.testing.assert_close(result[1][:, start:end], normalizer)
        assert bool((output[sum(counts):] == -99).all())
    assert len(calls) == (6 if group_size == 1 else 4)
    assert all(2 <= len(c) <= group_size + 1 and c[0] == 0 for c in calls)


@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize("strided", (False, True))
@pytest.mark.parametrize("separate_result", (False, True))
def test_ragged_prefill_preserves_padding_after_v_descale(
    monkeypatch, chunked, strided, separate_result,
):
    from triton.runtime.interpreter import InterpretedFunction
    from hcu_vllm_das.attention import e4m3_attention as attention, e5m2_scales

    if not hasattr(e5m2_scales._scale_rows, "fn"):
        pytest.skip("Triton JIT is unavailable")
    monkeypatch.setattr(e5m2_scales, "_scale_rows",
                        InterpretedFunction(e5m2_scales._scale_rows.fn))
    if chunked:
        monkeypatch.setattr(attention, "_PREFILL_SCRATCH_TARGET_BYTES", 1)
    native = ModuleType("vllm._custom_ops")
    native.cp_gather_cache = lambda *args: None
    monkeypatch.setitem(sys.modules, native.__name__, native)
    q = torch.randn(4, 8, 64, dtype=torch.bfloat16)
    key = torch.zeros(2, 64, 2, 64, dtype=torch.float8_e4m3fn)
    backing = torch.empty(4, 16, 64, dtype=q.dtype)
    out = backing[:, ::2] if strided else backing.view(8, 8, 64)[:4]
    cu = torch.empty(3, dtype=torch.int32)

    def vendor(**kw):
        # Only the equal-row workaround may append a query row.
        assert kw["q"].shape[0] == (3 if chunked else 4)
        valid = int(kw["cu_seqlens_q"][-1])
        result = torch.empty_like(kw["q"]) if separate_result else kw["out"]
        if result is not out:
            result.fill_(torch.nan)
        result[:valid].copy_(kw["q"][:valid])
        return result

    for first, total in ((1, 1), (0, 0), (0, 2), (3, 4)):
        cu.copy_(torch.tensor([0, first, total], dtype=cu.dtype))
        backing.fill_(-99)
        result = attention.run_e4m3_attention(vendor, dict(
            q=q, k=key, v=key, out=out, layout="bshd",
            cu_seqlens_q=cu, seqused_k=torch.tensor([4, 4], dtype=torch.int32),
            max_seqlen_q=3, max_seqlen_k=4, block_table=torch.arange(2)[:, None],
            v_descale=torch.tensor(0.5)))
        assert result is out
        torch.testing.assert_close(out[:total], q[:total] * 0.5, rtol=0, atol=0)
        assert (out[total:] == -99).all()
        if strided:
            assert (backing[:, 1::2] == -99).all()


@pytest.mark.parametrize("counts", [(1, 1), (0, 2), (2, 0), (1, 0), (0, 1), (0, 0)])
@pytest.mark.parametrize("wants_lse", [True, False])
@pytest.mark.parametrize("strided", [True, False])
def test_equal_packed_rows_keep_device_lengths(monkeypatch, counts, wants_lse, strided):
    from hcu_vllm_das.attention.e4m3_attention import _prefill_chunk

    native = ModuleType("vllm._custom_ops")
    native.cp_gather_cache = lambda *args: None
    monkeypatch.setitem(sys.modules, native.__name__, native)
    q = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    valid = sum(counts)
    backing = torch.full((2, 8, 64), -99, dtype=q.dtype)
    out = backing[:, ::2] if strided else backing.view(4, 4, 64)[:2]
    key = torch.zeros(2, 64, 2, 64, dtype=torch.float8_e4m3fn)
    cu = torch.tensor([0, counts[0], valid], dtype=torch.int32)
    aux = torch.empty(0)
    slopes = torch.ones(2, 4)

    def vendor(**kw):
        assert kw["cu_seqlens_q"] is cu
        assert kw["alibi_slopes"] is slopes
        assert kw["q"].shape[0] != cu.numel() - 1
        assert kw["k"].shape[0] != cu.numel() - 1
        assert kw["out"].is_contiguous() and kw["out"].shape == kw["q"].shape
        torch.testing.assert_close(kw["q"][:2], q)
        y = kw["out"].fill_(float("nan"))
        y[:valid].copy_(q[:valid] + 1)
        if kw.get("return_attn_probs"):
            lse = torch.full((4, y.shape[0]), float("nan"))
            lse[:, :valid] = 3.
            return y, lse, aux
        return y

    result = _prefill_chunk(vendor, dict(q=q, k=key, v=key, out=out, layout="bshd",
        cu_seqlens_q=cu, seqused_k=torch.tensor([4, 4], dtype=torch.int32),
        max_seqlen_q=2, max_seqlen_k=4, block_table=torch.arange(2)[:, None],
        alibi_slopes=slopes, return_softmax_lse=wants_lse))
    assert (result[0] if wants_lse else result) is out
    torch.testing.assert_close(out[:valid], q[:valid] + 1)
    assert (out[valid:] == -99).all()
    if strided:
        assert (backing[:, 1::2] == -99).all()
    if wants_lse:
        torch.testing.assert_close(result[1][:, :valid], torch.full((4, valid), 3.))
        assert result[2] is aux
