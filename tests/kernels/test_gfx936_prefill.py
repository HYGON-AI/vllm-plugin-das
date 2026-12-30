# SPDX-License-Identifier: Apache-2.0
"""Check packaged prefill against low-ID native attention on the same KV data."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(autouse=True)
def require_gfx936():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires HCU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")


@pytest.mark.hcu
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("blocks,tokens,route", [
    (32768, 129, "compact_8"), (32769, 129, "compact_64bit"),
    (65537, 129, "compact_64bit"), (32769, 512, "compact_64bit"),
    (65537, 1024, "compact_64bit"),
])
@torch.inference_mode()
def test_gfx936_pure_prompt_high_pages(monkeypatch, batch, blocks, tokens, route):
    from vllm_hcu.gfx936_fusions import aot
    from vllm_hcu.patch.import_coordinator import OptionalPatchUnavailable

    # gfx936 runners may have a different Triton ABI. Qualify before
    # importing the binary kernel, but still fail on missing packaged files.
    if reason := aot.unavailable_reason():
        pytest.skip(reason)
    from vllm_hcu.gfx936_fusions.attention import compact_prefill, dispatch
    from vllm_hcu.v1.attention import kv_cache_layout
    from vllm_hcu.v1.attention.backends import flash_attn as fa

    aot.install()
    monkeypatch.setattr(kv_cache_layout, "_worker_kv_cache_layout", "HND")
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")

    # Patch a private builder for this test, leaving the backend class intact.
    class Builder:
        vllm_config = SimpleNamespace(speculative_config=None)

        def build(self, prefix, meta):
            return meta

    backend = SimpleNamespace(FlashAttentionMetadataBuilder=Builder)
    try:
        dispatch.install_hcu_metadata(backend)
    except OptionalPatchUnavailable as exc:
        pytest.skip(str(exc))
    routes, packed = [], []
    monkeypatch.setattr(dispatch, "record", lambda cell, name, n: routes.append(name))
    pack = compact_prefill._pack_kv

    def capture(p, kbuf, vbuf, *args):
        pack(p, kbuf, vbuf, *args)
        packed.append((kbuf, vbuf))

    monkeypatch.setattr(compact_prefill, "_pack_kv", capture)
    torch.manual_seed(705)
    pages = (tokens + 63) // 64
    live = pages * batch
    query = (torch.randn(batch * tokens, 16, 256, device="cuda") * 0.3).bfloat16()
    data = (torch.randn(live, 2, 2, 64, 256, device="cuda") * 0.4).to(torch.float8_e5m2)
    storage = torch.empty((blocks, 2, 2, 64, 256), dtype=data.dtype, device="cuda")
    storage[-live:].view(torch.uint8).copy_(data.view(torch.uint8))
    cache = storage.transpose(2, 3)
    # The reference uses the same pages at small offsets with dense K and V.
    reference_cache = data.transpose(0, 1).contiguous().transpose(2, 3)
    ids = torch.arange(live - 1, -1, -1, device="cuda", dtype=torch.int32).view(batch, pages)
    table = torch.zeros(batch, 1280, device="cuda", dtype=torch.int32)[:, ::2]
    table[:, :pages] = ids + blocks - live
    assert not table.is_contiguous() and table[0, 0].item() == blocks - 1
    starts = torch.arange(batch + 1, dtype=torch.int32) * tokens
    lengths = torch.full((batch,), tokens, dtype=torch.int32)
    meta = Builder().build(0, SimpleNamespace(
        num_reqs=batch, num_actual_tokens=batch * tokens, max_query_len=tokens,
        max_seq_len=tokens, query_start_loc_cpu=starts, query_start_loc=starts.cuda(),
        seq_lens_cpu_upper_bound=lengths, seq_lens=lengths.cuda(), block_table=table,
        causal=True, use_cascade=False, scheduler_metadata=None, sliding_window=None,
        num_decodes=0, num_decode_tokens=0, prefill_max_query_len=tokens,
    ))
    unit = torch.ones(1, device="cuda")
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0, _k_scale=unit, _v_scale=unit)
    impl = fa.FlashAttentionImpl(
        num_heads=16, head_size=256, scale=0.0625, num_kv_heads=2,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="fp8_e5m2",
    )
    # [batch, page, K/V, head, token, dim] -> [live token, head, K/V, dim].
    ordered = data.float()[ids.long()].transpose(2, 4)
    expected_kv = ordered.flatten(1, 2)[:, :tokens].flatten(0, 1)
    for split in (False, True):
        monkeypatch.setattr(fa, "_SPLIT_PD", split)
        monkeypatch.setattr(fa, "_gfx936_prefill", None)
        meta.block_table = ids.contiguous()
        reference = impl.forward(layer, query, query, query, reference_cache, meta,
                                 torch.full_like(query, float("nan")))
        monkeypatch.setattr(fa, "_gfx936_prefill", backend._gfx936_prefill)
        meta.block_table = table
        output = impl.forward(layer, query, query, query, cache, meta,
                              torch.full_like(query, float("nan")))
        assert routes == [route], (split, routes)
        routes.clear()
        ((key, value),) = packed
        for actual, expected in zip((key, value), expected_kv.unbind(2)):
            torch.testing.assert_close(actual[:batch * tokens].float(), expected,
                                       atol=0, rtol=0)
            tail = actual[batch * tokens:batch * tokens + 256]
            assert tail.size(0) == 256 and (tail == 0).all()
        packed.clear()
        torch.testing.assert_close(output, reference, atol=0, rtol=0)

        if batch != 2 or blocks <= 32768:
            continue
        # Keep the first prompt and both KV histories unchanged. The last
        # queries of the second full causal prefill are a low-page oracle for
        # single-token and speculative decode, independent of the PA fallback.
        assert table[0, 0].item() * storage.stride(0) * storage.element_size() >= 2**31
        for tail in (1, 3):
            q = torch.cat((query[:tokens], query[-tail:]))
            mixed = SimpleNamespace(**vars(meta))
            mixed.num_actual_tokens = len(q)
            mixed.query_start_loc_cpu = torch.tensor([0, tokens, len(q)], dtype=torch.int32)
            mixed.query_start_loc = mixed.query_start_loc_cpu.cuda()
            # num_decodes counts only leading decodes. This one is last.
            builder = Builder()
            builder.vllm_config = SimpleNamespace(speculative_config=object() if tail > 1 else None)
            mixed = builder.build(0, mixed)
            result = impl.forward(layer, q, q, q, cache, mixed, torch.full_like(q, float("nan")))
            assert routes == ["stride_aware"] and not packed, (split, tail, routes)
            routes.clear()
            expected = torch.cat((reference[:tokens], reference[-tail:]))
            # The very first causal query sees just one V, without rounding
            # differences between the varlen and unified attention kernels.
            torch.testing.assert_close(result[0], expected[0], atol=0, rtol=0)
            torch.testing.assert_close(result.float(), expected.float(), atol=0.003, rtol=0.04)


@pytest.mark.hcu
@torch.inference_mode()
def test_prompt_pack_cache_miss_uses_live_lengths(monkeypatch):
    from vllm_hcu.gfx936_fusions.attention import compact_prefill as compact

    class Missing:
        hash = compact._PACK_ABI

        def __getitem__(self, grid):
            raise compact.BinaryUnavailable("_pack")

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(compact, "_pack", Missing())
    lengths = torch.tensor([3, 65, 129], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 2, 7, 136], dtype=torch.int32, device="cuda")
    table = torch.tensor([[5, 0, 0], [3, 2, 0], [0, 4, 1]], dtype=torch.int32, device="cuda")
    cache = torch.randn(6, 2, 2, 64, 256, device="cuda").to(torch.float8_e5m2)
    k, v = cache.unbind(1)
    ck, cq = torch.empty((2, 4), device="cuda", dtype=torch.int32)
    out = torch.full((2, 256, 2, 256), float("nan"), device="cuda", dtype=torch.bfloat16)
    p = dict(k=k, v=v, seqused_k=lengths, block_table=table, cu_seqlens_q=cu)
    with pytest.raises(compact.BinaryUnavailable):
        compact._pack_kv(p, *out.unbind(), ck, cq, lead=1, rows=8, max_k=129)
    compact._pack_kv(p, *out.unbind(), ck, cq, lead=0, rows=8, max_k=129)
    assert ck.tolist() == [0, 3, 68, 197]
    assert torch.equal(cq, cu)
    for actual, source in zip(out, (k, v)):
        pages = source.float()[table.long()].transpose(2, 3).flatten(1, 2)
        expected = torch.cat([pages[i, :n] for i, n in enumerate([3, 65, 129])])
        torch.testing.assert_close(actual[:197].float(), expected, atol=0, rtol=0)
        assert actual[197:].isnan().all()
