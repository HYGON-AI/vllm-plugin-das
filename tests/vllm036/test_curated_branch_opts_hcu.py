# SPDX-License-Identifier: Apache-2.0
"""Real-HCU parity and HIP Graph replay tests for curated vLLM 0.36 optimizations."""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.hcu


def _detect_hcu_arch() -> str:
    if not (getattr(torch.version, "hip", None) and torch.cuda.is_available()):
        pytest.skip("HCU HIP device not available")
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


@pytest.fixture(scope="module")
def hcu_arch():
    arch = _detect_hcu_arch()
    if os.environ.get("VLLM_PLUGINS") == "__disabled__":
        os.environ.pop("VLLM_PLUGINS", None)
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    _ = current_platform.device_name
    load_general_plugins()
    return arch


def _ref_attention(q, k, v, cu_q, seq_k, *, scale, causal=True, window=None, softcap=0.0):
    out = torch.zeros_like(q, dtype=torch.float32)
    q_heads, kv_heads = q.shape[1], k.shape[2]
    groups = q_heads // kv_heads
    batch = cu_q.shape[0] - 1
    for b in range(batch):
        q0, q1 = int(cu_q[b].item()), int(cu_q[b + 1].item())
        ql = q1 - q0
        kl = int(seq_k[b].item())
        if ql == 0 or kl == 0:
            continue
        qb = q[q0:q1].float().transpose(0, 1)  # [Hq, ql, D]
        kb = k[b, :kl].float().transpose(0, 1).repeat_interleave(groups, dim=0)
        vb = v[b, :kl].float().transpose(0, 1).repeat_interleave(groups, dim=0)
        scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale
        if softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap
        q_pos = torch.arange(kl - ql, kl, device=q.device)[:, None]
        k_pos = torch.arange(kl, device=q.device)[None, :]
        mask = torch.ones((ql, kl), dtype=torch.bool, device=q.device)
        if causal:
            mask &= k_pos <= q_pos
        if window is not None:
            mask &= k_pos >= (q_pos - window + 1)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[q0:q1] = torch.matmul(probs, vb).transpose(0, 1)
    return out


@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize(
    "kv_dtype",
    [
        "auto",
        "fp8_e5m2",
        pytest.param("fp8_e4m3", marks=pytest.mark.gfx938),
    ],
)
@pytest.mark.parametrize("softcap,window", [(1.5, None), (0.0, 16), (1.5, 16)])
def test_hcu_flash_softcap_and_window_parity_and_graph_replay(
    hcu_arch, layout_name, kv_dtype, softcap, window
):
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
    from vllm.v1.attention.backends.utils import KVCacheLayout
    from hcu_vllm_das.attention.flash_attn import HcuFlashAttentionImpl

    torch.manual_seed(410)
    num_heads, num_kv_heads, head_size = 8, 2, 128
    block_size = 64
    scale = head_size ** -0.5

    cache_cfg = CacheConfig(block_size=block_size, cache_dtype=kv_dtype)
    layout = getattr(KVCacheLayout, layout_name)
    cache_cfg.get_resolved_kv_cache_layout = lambda: layout

    vcfg = VllmConfig(cache_config=cache_cfg)
    with set_current_vllm_config(vcfg):
        impl = HcuFlashAttentionImpl(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            sliding_window=window,
            kv_cache_dtype=kv_dtype,
            logits_soft_cap=softcap if softcap > 0 else None,
            attn_type="decoder",
        )

    storage_dtype = torch.bfloat16 if kv_dtype == "auto" else torch.uint8
    num_blocks = 8
    if layout == KVCacheLayout.LBHNC:
        kv_cache = torch.zeros(
            (num_blocks, num_kv_heads, block_size, 2 * head_size),
            dtype=storage_dtype,
            device="cuda",
        )
    else:
        kv_cache = torch.zeros(
            (num_blocks, block_size, num_kv_heads, 2 * head_size),
            dtype=storage_dtype,
            device="cuda",
        ).transpose(1, 2)

    seq_lens_list = [29, 37]
    total_k = sum(seq_lens_list)
    k_raw = torch.randn(total_k, num_kv_heads, head_size, dtype=torch.bfloat16, device="cuda") * 1.2
    v_raw = torch.randn(total_k, num_kv_heads, head_size, dtype=torch.bfloat16, device="cuda") * 0.4
    slots = torch.cat([
        torch.arange(seq_lens_list[0], dtype=torch.int64, device="cuda"),
        block_size + torch.arange(seq_lens_list[1], dtype=torch.int64, device="cuda"),
    ])
    layer = NS(
        _k_scale=torch.tensor([0.5], dtype=torch.float32, device="cuda"),
        _v_scale=torch.tensor([0.75], dtype=torch.float32, device="cuda"),
    )
    impl.do_kv_cache_update(layer, k_raw, v_raw, kv_cache, slots)

    cu_q = torch.tensor([0, 7, 13], dtype=torch.int32, device="cuda")
    seq_k = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    block_table = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    meta = NS(
        num_actual_tokens=13,
        max_query_len=7,
        query_start_loc=cu_q,
        max_seq_len=max(seq_lens_list),
        seq_lens=seq_k,
        block_table=block_table,
        slot_mapping=slots[:13],
        causal=True,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        dcp_context_kv_lens=None,
    )
    q = torch.randn(13, num_heads, head_size, dtype=torch.bfloat16, device="cuda") * 1.2
    out = torch.empty_like(q)
    impl.forward(layer, q, None, None, kv_cache, meta, out)

    k_pad = torch.zeros(2, max(seq_lens_list), num_kv_heads, head_size, dtype=torch.bfloat16, device="cuda")
    v_pad = torch.zeros_like(k_pad)
    k_pad[0, :seq_lens_list[0]] = k_raw[:seq_lens_list[0]]
    k_pad[1, :seq_lens_list[1]] = k_raw[seq_lens_list[0]:]
    v_pad[0, :seq_lens_list[0]] = v_raw[:seq_lens_list[0]]
    v_pad[1, :seq_lens_list[1]] = v_raw[seq_lens_list[0]:]
    ref = _ref_attention(q, k_pad, v_pad, cu_q, seq_k, scale=scale, causal=True, window=window, softcap=softcap)
    cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    min_cos = 0.998 if kv_dtype == "auto" else 0.985
    assert cos > min_cos, f"layout={layout_name} kv={kv_dtype} softcap={softcap} window={window} cos={cos}"
    if softcap > 0.0:
        ref_uncapped = _ref_attention(
            q, k_pad, v_pad, cu_q, seq_k, scale=scale, causal=True, window=window, softcap=0.0
        )
        assert (ref - ref_uncapped).abs().max().item() > 0.05
        assert (out.float() - ref_uncapped).abs().max().item() > 0.05

    # Verify changed-input HIP Graph capture & replay
    static_q = q.clone()
    static_out = torch.empty_like(q)
    impl.forward(layer, static_q, None, None, kv_cache, meta, static_out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        impl.forward(layer, static_q, None, None, kv_cache, meta, static_out)
    torch.cuda.synchronize()
    q2 = torch.randn_like(q) * 0.4
    static_q.copy_(q2)
    g.replay()
    torch.cuda.synchronize()
    eager_out2 = torch.empty_like(q)
    impl.forward(layer, q2, None, None, kv_cache, meta, eager_out2)
    assert (static_out - eager_out2).abs().max().item() <= 1e-3


@pytest.mark.parametrize("attn_type", ["encoder_only", "encoder"])
def test_hcu_flash_encoder_only_ragged_tail_and_graph_replay(hcu_arch, attn_type):
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
    from hcu_vllm_das.attention.flash_attn import HcuFlashAttentionImpl

    torch.manual_seed(901)
    num_heads, head_size = 8, 64
    scale = head_size ** -0.5
    impl = HcuFlashAttentionImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        num_kv_heads=num_heads,
        attn_type=attn_type,
    )

    # 3 sequences with a 1-token final sequence plus 3 trailing unused graph rows.
    capacity = 12
    q = torch.randn(capacity, num_heads, head_size, dtype=torch.bfloat16, device="cuda") * 0.5
    k = torch.randn_like(q) * 0.5
    v = torch.randn_like(q) * 0.5
    # Poison unused rows with NaN to ensure device-side unused masking works.
    k[9:].fill_(float("nan"))
    v[9:].fill_(float("nan"))
    cu_q = torch.tensor([0, 5, 8, 9], dtype=torch.int32, device="cuda")
    meta = NS(
        num_actual_tokens=capacity,
        max_query_len=5,
        query_start_loc=cu_q,
        max_seq_len=5,
        seq_lens=torch.tensor([5, 3, 1], dtype=torch.int32, device="cuda"),
        block_table=torch.empty((0, 0), dtype=torch.int32, device="cuda"),
        slot_mapping=torch.empty((0,), dtype=torch.int64, device="cuda"),
        causal=False,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        dcp_context_kv_lens=None,
    )
    out = torch.empty_like(q)
    impl.forward(None, q, k, v, None, meta, out)
    assert torch.isfinite(out[:9]).all()

    # Bidirectional FP32 reference
    ref = torch.zeros((9, num_heads, head_size), dtype=torch.float32, device="cuda")
    for s0, s1 in ((0, 5), (5, 8), (8, 9)):
        qb = q[s0:s1].float().transpose(0, 1)
        kb = k[s0:s1].float().transpose(0, 1)
        vb = v[s0:s1].float().transpose(0, 1)
        probs = torch.softmax(torch.matmul(qb, kb.transpose(-1, -2)) * scale, dim=-1)
        ref[s0:s1] = torch.matmul(probs, vb).transpose(0, 1)
    cos = F.cosine_similarity(out[:9].float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"encoder_only cosine too low: {cos}"

    # Verify real CUDAGraph capture & changed-input/changed-length replay
    g_q, g_k, g_v = q.clone(), k.clone(), v.clone()
    g_cu = cu_q.clone()
    g_seq = meta.seq_lens.clone()
    g_meta = NS(**vars(meta))
    g_meta.query_start_loc = g_cu
    g_meta.seq_lens = g_seq
    g_out = torch.empty_like(q)
    impl.forward(None, g_q, g_k, g_v, None, g_meta, g_out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        impl.forward(None, g_q, g_k, g_v, None, g_meta, g_out)
    torch.cuda.synchronize()
    q2 = torch.randn_like(q) * 0.4
    k2 = torch.randn_like(k) * 0.4
    v2 = torch.randn_like(v) * 0.4
    k2[7:].fill_(float("nan"))
    v2[7:].fill_(float("nan"))
    g_q.copy_(q2)
    g_k.copy_(k2)
    g_v.copy_(v2)
    g_cu.copy_(torch.tensor([0, 3, 6, 7], dtype=torch.int32, device="cuda"))
    g_seq.copy_(torch.tensor([3, 3, 1], dtype=torch.int32, device="cuda"))
    g.replay()
    torch.cuda.synchronize()
    eager_out2 = torch.empty_like(q)
    impl.forward(None, q2, k2, v2, None, g_meta, eager_out2)
    assert torch.isfinite(g_out[:7]).all()
    assert torch.equal(g_out[:7], eager_out2[:7])


def test_e5m2_scales_mask_padding_preserves_e4m3_tail(hcu_arch):
    from hcu_vllm_das.attention.e5m2_scales import run_e5m2_attention

    tokens, heads, kv_heads, dim = 8, 4, 2, 64
    q = torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((2, 64, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
    v = torch.zeros_like(k)
    cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")
    out = torch.full((tokens, heads, dim), 123.0, dtype=torch.bfloat16, device="cuda")
    # Put NaN on valid prefix? No, put finite values on valid prefix [:5] and sentinel on tail [5:].
    out[:5] = 2.0
    kwargs = dict(
        q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q, layout="bshd",
        k_descale=torch.full((2, kv_heads), 0.5, dtype=torch.float32, device="cuda"),
        v_descale=torch.full((2, kv_heads), 3.0, dtype=torch.float32, device="cuda"),
    )
    run_e5m2_attention(lambda **kw: kw["out"], kwargs)
    assert (out[:5] == 6.0).all()
    assert (out[5:] == 123.0).all()


@pytest.mark.parametrize("window,width", [(1, 1), (5, 9), (511, 512), (512, 2048), (599, 2176)])
@pytest.mark.parametrize("rows,actual", [(1, 1), (7, 5), (8, 8), (41, 7)])
def test_hyv4_swa_graph_write_window_and_replay(hcu_arch, window, width, rows, actual):
    from hcu_vllm_das.models.hy_v4_flash.swa_graph import precompile_write_window, write_window

    table = torch.tensor([0, 0, 2, 2, 5, 7, 7], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([0, 2, 0, 180000, 600, 0], dtype=torch.int32, device="cuda")
    meta = NS(query_start_loc=table, seq_lens=lengths, num_actual_tokens=actual)
    buf = torch.full((rows + 1, width + 3), 937, dtype=torch.int32, device="cuda")
    precompile_write_window(buf[:rows, :width], window)
    assert write_window(buf[:rows, :width], meta, window)
    ref = torch.full(buf.shape, 937, dtype=torch.int32)
    ref[:rows, :width] = -1
    for i, end in enumerate([0, 1, 179997, 179998, 179999, 598, 599][:actual]):
        ref[i, :window] = torch.arange(end + 1 - window, end + 1).clamp_min(-1)
    assert torch.equal(buf.cpu(), ref)

    # Real CUDAGraph capture & changed-seq_lens replay (representative shape)
    if (window, width, rows, actual) == (512, 2048, 8, 8):
        g_buf = torch.full((rows + 1, width + 3), 937, dtype=torch.int32, device="cuda")
        g_tbl = table.clone()
        g_len = lengths.clone()
        g_meta = NS(query_start_loc=g_tbl, seq_lens=g_len, num_actual_tokens=actual)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            assert write_window(g_buf[:rows, :width], g_meta, window)
        torch.cuda.synchronize()
        g_len.copy_(torch.tensor([0, 5, 0, 1024, 900, 0], dtype=torch.int32, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        ref2 = torch.full(g_buf.shape, 937, dtype=torch.int32)
        ref2[:rows, :width] = -1
        for i, end in enumerate([3, 4, 1021, 1022, 1023, 898, 899][:actual]):
            ref2[i, :window] = torch.arange(end + 1 - window, end + 1).clamp_min(-1)
        assert torch.equal(g_buf.cpu(), ref2)


def test_hyv4_indexpool_fused_write_pool_parity_and_graph_replay(hcu_arch):
    from hcu_vllm_das.models.hy_v4_flash.indexpool_ops import INDEX_DIM, write_pool

    torch.manual_seed(897)
    n_pages, page_size = 6, 16
    # Include extra stride padding between pages to exercise 64-bit cache_stride.
    page_bytes = page_size * (INDEX_DIM + 4)
    padded_bytes = page_bytes + 64
    raw = torch.zeros((n_pages, padded_bytes), dtype=torch.uint8, device="cuda")
    cache = raw[:, :page_bytes].view(n_pages, page_size, INDEX_DIM + 4)

    table = torch.tensor([[2, 4, -1], [5, 0, 1]], dtype=torch.int32, device="cuda")
    owners = torch.tensor([0, 0, 1, 1, 0, 1, -1, 0], dtype=torch.int32, device="cuda")
    groups = torch.tensor([0, 17, 3, 33, 5, 49, 1, -1], dtype=torch.int32, device="cuda")
    active = torch.tensor([True, True, True, True, False, True, True, True], device="cuda")
    quant = torch.randint(0, 256, (8, INDEX_DIM), dtype=torch.uint8, device="cuda")
    scales = torch.randn(8, dtype=torch.float32, device="cuda")

    write_pool(cache, table, owners, groups, active, quant, scales)

    # Check exact bytes for active valid rows (0, 1, 2, 3) and zero for skipped rows (4..7)
    expected = torch.zeros_like(raw)
    scale_u8 = scales.view(torch.uint8).reshape(8, 4)
    for i in (0, 1, 2, 3):
        req = int(owners[i].item())
        g = int(groups[i].item())
        page = int(table[req, g // page_size].item())
        slot = g % page_size
        expected[page, slot * INDEX_DIM : (slot + 1) * INDEX_DIM] = quant[i]
        s_off = page_size * INDEX_DIM + slot * 4
        expected[page, s_off : s_off + 4] = scale_u8[i]
    assert torch.equal(raw, expected)

    # Verify HIP Graph replay with changed keys/scales
    raw.zero_()
    static_q = quant.clone()
    static_s = scales.clone()
    write_pool(cache, table, owners, groups, active, static_q, static_s)
    torch.cuda.synchronize()
    raw.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        write_pool(cache, table, owners, groups, active, static_q, static_s)
    torch.cuda.synchronize()
    q2 = torch.randint(0, 256, (8, INDEX_DIM), dtype=torch.uint8, device="cuda")
    s2 = torch.randn(8, dtype=torch.float32, device="cuda")
    static_q.copy_(q2)
    static_s.copy_(s2)
    raw.zero_()
    g.replay()
    torch.cuda.synchronize()
    raw_ref = torch.zeros_like(raw)
    cache_ref = raw_ref[:, :page_bytes].view(n_pages, page_size, INDEX_DIM + 4)
    write_pool(cache_ref, table, owners, groups, active, q2, s2)
    assert torch.equal(raw, raw_ref)


def test_gdn_ck_prefill_varlen_reuse_and_grouped_carry_hcu(hcu_arch):
    from hcu_vllm_das import gdn_ck_prefill as ck
    import torch.nn.functional as F

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    T, Hk, Hv, D = 256, 4, 8, 128
    q = F.normalize(torch.randn((1, T, Hk, D), device=device, dtype=torch.bfloat16), p=2, dim=-1)
    k = F.normalize(torch.randn((1, T, Hk, D), device=device, dtype=torch.bfloat16), p=2, dim=-1)
    v = torch.randn((1, T, Hv, D), device=device, dtype=torch.bfloat16) * 0.1
    g = -torch.rand((1, T, Hv), device=device, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn((1, T, Hv), device=device, dtype=torch.float32))
    cu32 = torch.tensor([0, 96, 256], device=device, dtype=torch.int32)
    init = torch.randn((2, Hv, D, D), device=device, dtype=torch.float32) * 0.05

    # Attach validated host bounds snapshot to verify _packed_cu reuse across calls.
    snap = (0, 96, 256)
    setattr(cu32.untyped_storage(), ck._HOST_BOUNDS, snap)
    setattr(cu32, ck._HOST_BOUNDS, snap)

    res1 = ck.try_ck_prefill(
        q, k, v, g, beta, init.clone(), True, cu_seqlens=cu32, use_qk_l2norm_in_kernel=False,
    )
    assert res1 is not None
    packed_after_first = getattr(cu32, ck._PACKED_CU)
    res2 = ck.try_ck_prefill(
        q, k, v, g, beta, init.clone(), True, cu_seqlens=cu32, use_qk_l2norm_in_kernel=False,
    )
    assert res2 is not None
    assert getattr(cu32, ck._PACKED_CU)[2] is packed_after_first[2]
    assert torch.equal(res1[0], res2[0])
    assert torch.equal(res1[1], res2[1])

    # Grouped carry (block=128 splits the 160-token second sequence across groups)
    # must match single-group CK execution closely.
    res_grouped = ck.try_ck_prefill(
        q, k, v, g, beta, init.clone(), True, cu_seqlens=cu32,
        use_qk_l2norm_in_kernel=False, block=128,
    )
    assert res_grouped is not None
    assert (res_grouped[0].float() - res1[0].float()).abs().max().item() < 1e-3
    assert (res_grouped[1].float() - res1[1].float()).abs().max().item() < 1e-3

    # Verify output_final_state=False returns None state.
    res_no_state = ck.try_ck_prefill(
        q, k, v, g, beta, init.clone(), False, cu_seqlens=cu32, use_qk_l2norm_in_kernel=False,
    )
    assert res_no_state is not None and res_no_state[1] is None


def test_prefill_gather_stride544_bitwise_exact_hcu(hcu_arch):
    import flash_attn
    from hcu_vllm_das.attention import prefill_gather as gather
    from vllm._custom_ops import cp_gather_cache

    device = torch.device("cuda:0")
    torch.manual_seed(11)
    B, Hq, Hkv, D, BS = 2, 16, 2, 256, 16
    k_cache = torch.randn((32, BS, Hkv, D), device=device, dtype=torch.bfloat16)
    v_cache = torch.randn((32, BS, Hkv, D), device=device, dtype=torch.bfloat16)
    bt = torch.arange(32, device=device, dtype=torch.int32).view(B, -1)
    seq_k = torch.tensor([140, 210], device=device, dtype=torch.int32)
    cuq = torch.tensor([0, 140, 350], device=device, dtype=torch.int32)
    q = torch.randn((350, Hq, D), device=device, dtype=torch.bfloat16)
    out_544 = torch.empty_like(q)

    kwargs = dict(
        q=q, k=k_cache, v=v_cache, out=out_544,
        cu_seqlens_q=cuq, max_seqlen_q=210, max_seqlen_k=210,
        block_table=bt, seqused_k=seq_k, causal=True, softmax_scale=D ** -0.5,
    )
    captured_strides = []
    def vendor_wrapper(**kw):
        captured_strides.append((kw["k"].stride(), kw["v"].stride()))
        return flash_attn.flash_attn_varlen_func(**kw)

    gather.run(vendor_wrapper, kwargs, "LBNHC", total_k_bound=350)
    assert captured_strides == [((544, 256, 1), (544, 256, 1))]

    # Compare bit-exact against contiguous stride-512 reference.
    cap = 350 + 255
    gk512 = torch.zeros((cap, Hkv, D), device=device, dtype=torch.bfloat16)
    gv512 = torch.zeros_like(gk512)
    for h in range(Hkv):
        cp_gather_cache(k_cache[:, :, h, :], gk512[:, h, :], bt, cuq, B)
        cp_gather_cache(v_cache[:, :, h, :], gv512[:, h, :], bt, cuq, B)
    out_512 = torch.empty_like(q)
    flash_attn.flash_attn_varlen_func(
        q=q, k=gk512, v=gv512, out=out_512,
        cu_seqlens_q=cuq, cu_seqlens_k=cuq, max_seqlen_q=210, max_seqlen_k=210,
        causal=True, softmax_scale=D ** -0.5, fa_version=2,
    )
    assert torch.equal(out_544, out_512)


@pytest.mark.parametrize("seqlen,nheads,headdim,rot_half", [
    (128, 16, 72, 36),
    (1280, 16, 72, 36),
    (256, 8, 64, 32),
    (256, 12, 128, 32),
])
def test_qwen_vision_strided_rotary_bitwise_exact_hcu(hcu_arch, seqlen, nheads, headdim, rot_half):
    from flash_attn.ops.triton.rotary import apply_rotary
    from hcu_vllm_das.qwen_vision_rotary import rotary_strided_qk

    device = torch.device("cuda:0")
    torch.manual_seed(13)
    qkv = torch.randn((seqlen, 1, 3 * nheads * headdim), device=device, dtype=torch.bfloat16)
    cos = torch.randn((seqlen, rot_half), device=device, dtype=torch.bfloat16)
    sin = torch.randn((seqlen, rot_half), device=device, dtype=torch.bfloat16)

    qkv_v = qkv.view(seqlen, 1, 3, nheads, headdim).permute(1, 0, 2, 3, 4)
    qk_strided = qkv_v[:, :, :2].permute(2, 0, 1, 3, 4).squeeze(1)
    assert not qk_strided.is_contiguous()

    actual = rotary_strided_qk(qk_strided, cos, sin)
    assert actual is not None and actual.is_contiguous()
    ref = apply_rotary(qk_strided.contiguous(), cos, sin, interleaved=False)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("ssm_dtype", [torch.float32, torch.bfloat16])
def test_gdn_mtp_fused_parity_and_graph_replay_hcu(hcu_arch, ssm_dtype):
    """AITER fused GDN MTP decode matches Core causal_conv1d+fused_mtp with exact graph replay."""
    from types import SimpleNamespace

    from aiter.ops.fla import fused_gdn_conv_ssm_mtp_decode
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qgdn
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from hcu_vllm_das import gdn_mtp_fused

    device = torch.device("cuda")
    torch.manual_seed(17)
    hk, hv, d = 16, 32, 128
    cd = (2 * hk + hv) * d
    q_max = 4
    # Ragged 3 requests with a trailing NULL_BLOCK_ID=0 padding request.
    qsl = torch.tensor([0, 4, 6, 10, 14], dtype=torch.int32, device=device)
    l_tok = 14
    num_slots = 24
    qkvz = torch.randn(l_tok, cd + hv * d, dtype=torch.bfloat16, device=device) * 0.2
    mixed_qkv, z_flat = qkvz.split([cd, hv * d], dim=-1)
    output_gate = z_flat.view(l_tok, hv, d)
    ba = torch.randn(l_tok, 2 * hv, dtype=torch.bfloat16, device=device) * 0.2
    b_in, a_in = ba.split([hv, hv], dim=-1)
    conv_w = torch.randn(cd, 1, 4, dtype=torch.bfloat16, device=device) * 0.2
    a_log = torch.randn(hv, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(hv, dtype=torch.bfloat16, device=device) * 0.1
    norm_w = torch.randn(d, dtype=torch.float32, device=device) * 0.2 + 1.0

    # Exercise real BLNHC multi-layer strided KV cache pools (is_contiguous() == False).
    cs_pool = torch.randn(num_slots, 2, 3 + q_max - 1, cd, dtype=torch.bfloat16, device=device) * 0.2
    cs0 = cs_pool[:, 1]
    assert not cs0.is_contiguous()
    cs0[0].zero_()
    ssm_pool = torch.randn(num_slots, 2, hv, d, d, dtype=ssm_dtype, device=device) * 0.1
    ssm0 = ssm_pool[:, 1]
    assert not ssm0.is_contiguous()
    ssm0[0].zero_()
    state_idx = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [0, 0, 0, 0]],
        dtype=torch.int32,
        device=device,
    )
    num_acc = torch.tensor([3, 1, 4, 1], dtype=torch.int32, device=device)

    cs_ref, ssm_ref = cs0.clone(), ssm0.clone()
    x_conv = causal_conv1d_update(
        mixed_qkv.clone(),
        cs_ref.transpose(-1, -2),
        conv_w.view(cd, 4),
        None,
        "silu",
        conv_state_indices=state_idx[:, 0],
        num_accepted_tokens=num_acc,
        query_start_loc=qsl,
        max_query_len=q_max,
        validate_data=False,
    )
    ref_out = torch.zeros((l_tok, hv, d), dtype=torch.bfloat16, device=device)
    qgdn.fused_mtp_decode_impl()(
        mixed_qkv=x_conv,
        a=a_in,
        b=b_in,
        A_log=a_log,
        dt_bias=dt_bias,
        state_indices=state_idx,
        cu_seqlens=qsl,
        num_accepted_tokens=num_acc,
        state=ssm_ref,
        output_gate=output_gate,
        norm_weight=norm_w,
        out=ref_out,
        scale=d**-0.5,
        norm_eps=1e-6,
        output_gate_activation="silu",
    )

    cs_ait = cs_pool.clone()[:, 1]
    ssm_ait = ssm_pool.clone()[:, 1]
    assert not cs_ait.is_contiguous() and not ssm_ait.is_contiguous()
    ait_out = torch.zeros((l_tok, hv, d), dtype=torch.bfloat16, device=device)
    layer = SimpleNamespace(
        beta_scale=1.0,
        use_replayssm=False,
        head_k_dim=d,
        head_v_dim=d,
        conv_kernel_size=4,
        activation="silu",
        tp_size=1,
        num_k_heads=hk,
        num_v_heads=hv,
        kv_cache=(cs_ait, ssm_ait),
        conv1d=SimpleNamespace(weight=conv_w, bias=None),
        A_log=a_log,
        dt_bias=dt_bias,
        norm=SimpleNamespace(weight=norm_w, norm_before_gate=True, activation="silu"),
        layer_norm_epsilon=1e-6,
    )
    meta = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=4,
        num_actual_tokens=l_tok,
        spec_sequence_masks=torch.ones(l_tok, dtype=torch.bool, device=device),
        spec_state_indices_tensor=state_idx,
        spec_query_start_loc=qsl,
        num_accepted_tokens=num_acc,
    )

    assert gdn_mtp_fused.try_forward(
        fused_gdn_conv_ssm_mtp_decode,
        layer,
        mixed_qkv,
        b_in,
        a_in,
        output_gate,
        ait_out,
        meta,
    )
    assert cs_ait[0].abs().max().item() == 0.0
    assert ssm_ait[0].abs().max().item() == 0.0
    assert ait_out[10:].abs().max().item() == 0.0
    assert torch.equal(cs_ait[state_idx[:3, 0]], cs_ref[state_idx[:3, 0]])
    cos = torch.nn.functional.cosine_similarity(
        ait_out[:10].float().flatten(), ref_out[:10].float().flatten(), dim=0
    ).item()
    assert cos > 0.9999
    assert (ait_out[:10].float() - ref_out[:10].float()).abs().max().item() < 0.02

    # Changed-input HIP Graph capture & replay must match eager bit-for-bit.
    g_qkv = mixed_qkv.clone()
    g_cs = cs0.clone()
    g_ssm = ssm0.clone()
    g_out = torch.zeros_like(ait_out)
    layer.kv_cache = (g_cs, g_ssm)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        assert gdn_mtp_fused.try_forward(
            fused_gdn_conv_ssm_mtp_decode,
            layer,
            g_qkv,
            b_in,
            a_in,
            output_gate,
            g_out,
            meta,
        )
    qkv2 = torch.randn_like(g_qkv) * 0.2
    cs2 = torch.randn_like(g_cs) * 0.2
    cs2[0].zero_()
    ssm2 = torch.randn_like(g_ssm) * 0.1
    ssm2[0].zero_()
    g_qkv.copy_(qkv2)
    g_cs.copy_(cs2)
    g_ssm.copy_(ssm2)
    g.replay()
    torch.cuda.synchronize()

    e_cs, e_ssm = cs2.clone(), ssm2.clone()
    e_out = torch.zeros_like(g_out)
    layer.kv_cache = (e_cs, e_ssm)
    assert gdn_mtp_fused.try_forward(
        fused_gdn_conv_ssm_mtp_decode,
        layer,
        qkv2,
        b_in,
        a_in,
        output_gate,
        e_out,
        meta,
    )
    assert torch.equal(g_out[:10], e_out[:10])
    assert torch.equal(g_cs, e_cs)
    assert torch.equal(g_ssm, e_ssm)


def test_gdn_conv1d_prefill_mixed_parity_or_arch_guard_hcu(hcu_arch):
    """On gfx936 AITER mixed prefill conv1d matches Core bit-for-bit; on gfx938 it cleanly declines."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from hcu_vllm_das import gdn_conv1d_prefill

    device = torch.device("cuda")
    torch.manual_seed(29)
    dim = 8192
    lens = [128, 384]
    total = sum(lens)
    x_t = torch.randn(total, dim, dtype=torch.bfloat16, device=device) * 0.2
    x = x_t.T  # [8192, T] channel-first stride(0)==1
    w = torch.randn(dim, 4, dtype=torch.bfloat16, device=device) * 0.2
    cs0 = torch.randn(4, dim, 3, dtype=torch.bfloat16, device=device) * 0.2
    qsl = torch.tensor([0, 128, total], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2], dtype=torch.int32, device=device)
    has_init = torch.tensor([False, True], dtype=torch.bool, device=device)
    meta = SimpleNamespace(
        num_prefills=2,
        num_decodes=0,
        num_spec_decodes=0,
        num_prefill_tokens=total,
        num_actual_tokens=total,
        spec_sequence_masks=None,
        _hcu_conv_max_length=max(lens),
    )

    cs_ait = cs0.clone()
    hit, out_ait = gdn_conv1d_prefill.try_run(
        x, w, None, cs_ait, qsl, slots, has_init, "silu", meta, False
    )
    if hcu_arch == "gfx936":
        assert hit is True
        cs_ref = cs0.clone()
        out_ref = causal_conv1d_fn(
            x.clone(),
            w,
            None,
            cs_ref,
            qsl,
            cache_indices=slots,
            has_initial_state=has_init,
            activation="silu",
        )
        assert torch.equal(out_ait, out_ref)
        assert torch.equal(cs_ait[slots], cs_ref[slots])
    else:
        assert (hit, out_ait) == (False, None)


def test_qwen4_hc_combine_norm_boltops_parity_and_graph_replay_hcu(hcu_arch):
    """BoltOPs row-split hc_combine_norm matches Core and replays cleanly in HIP graphs."""
    import vllm.models.qwen4_exp.amd.ops.hc as hc_mod
    from hcu_vllm_das.qwen4 import hc_combine_norm as hc_opt

    orig_fn = getattr(hc_mod.hc_combine_norm, "__wrapped__", hc_mod.hc_combine_norm)
    assert hc_opt.install() is True

    device = torch.device("cuda")
    torch.manual_seed(31)
    hc_count, h = 4, 2048
    hh = hc_count * h
    nw = torch.randn(hh, dtype=torch.bfloat16, device=device) * 0.2
    for rows in (64, 512, 1024):
        res = torch.randn(rows, hh, dtype=torch.bfloat16, device=device) * 0.2
        bo = torch.randn(rows, h, dtype=torch.bfloat16, device=device) * 0.2
        inj = torch.randn(rows, hc_count, dtype=torch.bfloat16, device=device) * 0.2
        ref_out, ref_xn = orig_fn(res, bo, inj, nw, 1e-6, hc_count)
        got_out, got_xn = hc_mod.hc_combine_norm(res, bo, inj, nw, 1e-6, hc_count)
        assert torch.equal(got_out, ref_out)
        assert (got_xn.float() - ref_xn.float()).abs().max().item() <= 0.02

    # Changed-input HIP Graph replay on the row-split branch (rows=512).
    res_g = torch.randn(512, hh, dtype=torch.bfloat16, device=device) * 0.2
    bo_g = torch.randn(512, h, dtype=torch.bfloat16, device=device) * 0.2
    inj_g = torch.randn(512, hc_count, dtype=torch.bfloat16, device=device) * 0.2
    _ = hc_mod.hc_combine_norm(res_g, bo_g, inj_g, nw, 1e-6, hc_count)
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        g_out, g_xn = hc_mod.hc_combine_norm(res_g, bo_g, inj_g, nw, 1e-6, hc_count)
    res2 = torch.randn_like(res_g) * 0.2
    bo2 = torch.randn_like(bo_g) * 0.2
    inj2 = torch.randn_like(inj_g) * 0.2
    res_g.copy_(res2)
    bo_g.copy_(bo2)
    inj_g.copy_(inj2)
    g.replay()
    torch.cuda.synchronize()
    e_out, e_xn = hc_mod.hc_combine_norm(res2, bo2, inj2, nw, 1e-6, hc_count)
    assert torch.equal(g_out, e_out)
    assert torch.equal(g_xn, e_xn)


def test_skinny_lm_head_parity_padding_and_graph_replay_hcu(hcu_arch, monkeypatch):
    """Selective skinny BF16 LM Head GEMM, padded argmax, and grouped BMM match Core & replay cleanly."""
    from types import SimpleNamespace

    from vllm.model_executor.layers import logits_processor as lp_mod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from hcu_vllm_das import skinny_lm_head

    assert skinny_lm_head.install() is True
    device = torch.device("cuda")
    torch.manual_seed(37)
    k = 2048
    if hcu_arch == "gfx938":
        n, m_test, vocab_start, num_pad = 124160, 8, 124160, 64
    else:
        n, m_test, vocab_start, num_pad = 248320, 24, 0, 64

    weight = torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02
    x = torch.randn(m_test, k, dtype=torch.bfloat16, device=device) * 0.2
    # Plant a distinct winner per row inside valid range [0, n - num_pad).
    expected_local = torch.arange(10, 10 + m_test, dtype=torch.int64, device=device)
    for row in range(m_test):
        weight[expected_local[row]] = x[row] * 4.0
    # Poison padded tail rows with a STRONGER x-correlated vector (x * 8.0) so
    # unmasked argmax provably selects the padded tail, ensuring valid_n masking
    # is genuinely exercised rather than passing vacuously.
    for row in range(m_test):
        weight[n - num_pad + row] = x[row] * 8.0

    monkeypatch.setattr(
        lp_mod,
        "get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.bfloat16)),
    )
    lp = lp_mod.LogitsProcessor(
        vocab_start + n,
        org_vocab_size=vocab_start + n - num_pad,
        scale=1.0,
        soft_cap=None,
    )
    lm_head = SimpleNamespace(
        weight=weight,
        tp_size=1,
        org_vocab_size=vocab_start + n - num_pad,
        org_vocab_size_padded=vocab_start + n,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=vocab_start,
            num_org_vocab_padding=num_pad,
            num_added_elements_padded=0,
            num_org_elements_padded=n,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )

    with torch.no_grad():
        got_logits = lp._apply_head(lm_head, x, None)
        ref_logits = torch.nn.functional.linear(x, weight)
        assert (got_logits.float() - ref_logits.float()).abs().max().item() <= 0.0625
        cos = torch.nn.functional.cosine_similarity(
            got_logits.float().flatten(), ref_logits.float().flatten(), dim=0
        ).item()
        assert cos > 0.99999

        # Confirm unmasked argmax indeed lands in the poisoned padded tail.
        unmasked_top = ref_logits.argmax(dim=-1)
        assert torch.all(unmasked_top >= n - num_pad)

        got_top = lp.get_top_tokens(lm_head, x, None)
        assert torch.equal(got_top, expected_local + vocab_start)

        # Shared larger head: org_vocab_size < vocab_start + n - num_pad must clamp valid_n!
        weight_cutoff = weight.clone()
        for row in range(m_test):
            weight_cutoff[5000 + row] = x[row] * 10.0
        unmasked_cutoff_top = torch.nn.functional.linear(x, weight_cutoff).argmax(dim=-1)
        assert torch.all((unmasked_cutoff_top >= 5000) & (unmasked_cutoff_top < 5000 + m_test))
        lm_head_cutoff = SimpleNamespace(
            weight=weight_cutoff,
            tp_size=1,
            org_vocab_size=vocab_start + n - num_pad,
            org_vocab_size_padded=vocab_start + n,
            shard_indices=lm_head.shard_indices,
            quant_method=UnquantizedEmbeddingMethod(),
        )
        lp_cutoff = lp_mod.LogitsProcessor(
            vocab_start + n,
            org_vocab_size=vocab_start + 4096,
            scale=1.0,
            soft_cap=None,
        )
        got_cutoff = lp_cutoff.get_top_tokens(lm_head_cutoff, x, None)
        assert torch.equal(got_cutoff, expected_local + vocab_start)

        # Also verify grouped BMM helper parity.
        bmm_logits = skinny_lm_head._grouped_bmm_project(x, weight)
        assert (bmm_logits.float() - ref_logits.float()).abs().max().item() <= 0.0625

        # Changed-input HIP Graph replay for both GEMM and fused argmax.
        xg = x.clone()
        _ = lp._apply_head(lm_head, xg, None)
        _ = lp.get_top_tokens(lm_head, xg, None)
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            gl = lp._apply_head(lm_head, xg, None)
            gt = lp.get_top_tokens(lm_head, xg, None)
        x2 = x.flip(0).contiguous()
        xg.copy_(x2)
        g.replay()
        torch.cuda.synchronize()
        el = lp._apply_head(lm_head, x2, None)
        et = lp.get_top_tokens(lm_head, x2, None)
        assert torch.equal(gl, el)
        assert torch.equal(gt, et)


def test_qwen3_next_fused_qk_rope_gate_hcu_parity_and_graph_replay(hcu_arch):
    """Verify Core 0.36 fused_qk_rmsnorm_rope_gate parity and HIP Graph replay on HCU."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.models.qwen3_next import (
        Qwen3NextRMSNorm,
        fused_qk_rmsnorm_rope_gate,
    )

    device = torch.device("cuda")
    torch.manual_seed(41)
    head_dim, rot_dim, eps = 256, 64, 1e-6
    num_heads, num_kv_heads = 16, 2
    with set_current_vllm_config(VllmConfig()):
        q_norm = Qwen3NextRMSNorm(head_dim, eps=eps).to(device=device, dtype=torch.bfloat16)
        k_norm = Qwen3NextRMSNorm(head_dim, eps=eps).to(device=device, dtype=torch.bfloat16)
        rope = get_rope(
            head_size=head_dim,
            max_position=8192,
            is_neox_style=True,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
            dtype=torch.bfloat16,
        ).to(device)

    for rows in (1, 16, 512):
        qkv = torch.randn(
            (rows, num_heads * 2 * head_dim + 2 * num_kv_heads * head_dim),
            dtype=torch.bfloat16,
            device=device,
        ) * 0.2
        pos = torch.arange(rows, dtype=torch.int64, device=device).unsqueeze(0).expand(3, rows).contiguous()

        q_gate, k_in, _ = qkv.split(
            [num_heads * 2 * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim],
            dim=-1,
        )
        q_ref, gate_ref = torch.chunk(q_gate.view(rows, num_heads, 2 * head_dim), 2, dim=-1)
        q_ref = q_norm(q_ref.reshape(rows, num_heads, head_dim)).view(rows, -1)
        k_ref = k_norm(k_in.view(rows, num_kv_heads, head_dim)).view(rows, -1)
        q_ref, k_ref = rope(pos, q_ref, k_ref)
        gate_ref = gate_ref.reshape(rows, -1)

        q_got, k_got, gate_got = fused_qk_rmsnorm_rope_gate(
            q_gate,
            k_in,
            q_norm.weight,
            k_norm.weight,
            rope.cos_sin_cache,
            pos,
            eps,
            num_heads,
            num_kv_heads,
            head_dim,
            rope.rotary_dim,
            norm_beta=1.0,
            mrope_section=tuple(rope.mrope_section),
        )
        assert (q_got.float() - q_ref.float()).abs().max().item() <= 0.03125
        assert (k_got.float() - k_ref.float()).abs().max().item() <= 0.03125
        assert torch.equal(gate_got, gate_ref)

    # Changed-input HIP Graph replay check.
    qkv_g = torch.randn(
        (8, num_heads * 2 * head_dim + 2 * num_kv_heads * head_dim),
        dtype=torch.bfloat16,
        device=device,
    ) * 0.2
    pos_g = torch.arange(8, dtype=torch.int64, device=device).unsqueeze(0).expand(3, 8).contiguous()

    def _run():
        qg, kk, _ = qkv_g.split(
            [num_heads * 2 * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim],
            dim=-1,
        )
        return fused_qk_rmsnorm_rope_gate(
            qg,
            kk,
            q_norm.weight,
            k_norm.weight,
            rope.cos_sin_cache,
            pos_g,
            eps,
            num_heads,
            num_kv_heads,
            head_dim,
            rope.rotary_dim,
            norm_beta=1.0,
            mrope_section=tuple(rope.mrope_section),
        )

    _ = _run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gq, gk, gg = _run()
    qkv_g.copy_(qkv_g.flip(0))
    pos_g.add_(13)
    g.replay()
    torch.cuda.synchronize()
    eq, ek, eg = _run()
    assert torch.equal(gq, eq)
    assert torch.equal(gk, ek)
    assert torch.equal(gg, eg)


def test_v41_target_engram_host_staging_graph_replay_hcu(
    hcu_arch, monkeypatch: pytest.MonkeyPatch
):
    """Verify real HcuV41HostEngram + PrivateEngramEmbedding UVA lookup replays inside a HIP Graph."""
    from vllm.models.deepseek_v41.common import engram as native
    from hcu_vllm_das.v41_engram_int4 import PrivateEngramEmbedding
    from hcu_vllm_das.v41_target_engram import HcuV41HostEngram

    torch.manual_seed(43)
    vocab, cols, head_dim, max_tokens = 64, 4, 256, 8
    monkeypatch.setattr(native, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(native, "get_engram_dp_size", lambda: 1)
    monkeypatch.setattr(
        native,
        "get_engram_dp_group",
        lambda: NS(rank_in_group=0, world_size=1),
    )

    table = PrivateEngramEmbedding(
        vocab,
        head_dim,
        (16, 16, 16, 16),
        cpu_offload=True,
        dp_shared_memory=False,
        use_thp=False,
        quant_config=NS(engram_embed_int4=True),
    )
    assert table.weight.is_pinned() and table.weight_scale_inv.is_pinned()
    raw_packed = torch.randint(
        -2**31, 2**31 - 1, table.weight.shape, dtype=torch.int32
    )
    raw_scales = (torch.rand(table.weight_scale_inv.shape) * 0.5 + 0.1).to(
        torch.bfloat16
    )
    table.weight.data.copy_(raw_packed)
    table.weight_scale_inv.data.copy_(raw_scales)

    def _ref_decode(ids_cpu: torch.Tensor) -> torch.Tensor:
        w = raw_packed[ids_cpu]  # [T, H, 32]
        sc = raw_scales[ids_cpu].float()  # [T, H, 8]
        shifts = torch.arange(8, dtype=torch.int32) * 4
        nibs = ((w.unsqueeze(-1) >> shifts) & 15) - 8  # [T, H, 32, 8]
        vals = nibs.float().reshape(ids_cpu.shape[0], cols, 8, 32)
        return (vals * sc.unsqueeze(-1)).reshape(ids_cpu.shape[0], cols, 256).to(
            torch.bfloat16
        )

    obj = object.__new__(HcuV41HostEngram)
    torch.nn.Module.__init__(obj)
    obj.embed_tokens = table
    with torch.device("cuda"):
        obj._init_staging(max_tokens, head_dim)
    assert obj._prefetch_stream is None and obj._prefetch_done is None
    assert obj.staged_rows.is_cuda
    assert obj.staged_rows.shape == (max_tokens, cols, head_dim)

    ids1 = torch.randint(0, vocab, (max_tokens, cols), dtype=torch.int64)
    g_ids = ids1.to("cuda")
    # Warm up Triton kernel eagerly before capture.
    obj.embed_tokens.lookup(g_ids, obj.staged_rows)
    torch.cuda.synchronize()
    assert torch.equal(obj.staged_rows.cpu(), _ref_decode(ids1))

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        obj.embed_tokens.lookup(g_ids, obj.staged_rows)
    torch.cuda.synchronize()

    ids2 = torch.randint(0, vocab, (max_tokens, cols), dtype=torch.int64)
    g_ids.copy_(ids2.to("cuda"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(obj.staged_rows.cpu(), _ref_decode(ids2))


def test_mla_value_bmm_graph_capture_non_mult16_after_eager_warmup_hcu(hcu_arch):
    """Verify eager warmup at M=2048 enables direct HIP Graph capture at non-16x M=1000."""
    if hcu_arch != "gfx938":
        return
    from hcu_vllm_das import mla_value_bmm

    torch.manual_seed(47)
    device = torch.device("cuda")
    h, k, n = 16, 128, 128
    w = torch.randn((h, k, n), dtype=torch.bfloat16, device=device) * 0.1

    # Eager warmup strictly with M divisible by 16 (simulating profile_run).
    x_warm = torch.randn((2048, h, k), dtype=torch.bfloat16, device=device) * 0.1
    out_warm = torch.empty((2048, h, n), dtype=torch.bfloat16, device=device)
    assert mla_value_bmm.can_use_mla_value_bmm(x_warm, w, out_warm) is True
    mla_value_bmm.mla_value_bmm(x_warm, w, out_warm)
    torch.cuda.synchronize()

    # Capture directly at M=1000 (1000 % 16 == 8 != 0) without prior eager call for M=1000!
    x_g = torch.randn((1000, h, k), dtype=torch.bfloat16, device=device) * 0.1
    out_g = torch.empty((1000, h, n), dtype=torch.bfloat16, device=device)
    assert mla_value_bmm.can_use_mla_value_bmm(x_g, w, out_g) is True
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mla_value_bmm.mla_value_bmm(x_g, w, out_g)
    torch.cuda.synchronize()

    x2 = torch.randn((1000, h, k), dtype=torch.bfloat16, device=device) * 0.1
    x_g.copy_(x2)
    g.replay()
    torch.cuda.synchronize()

    ref = torch.bmm(x2.transpose(0, 1), w).transpose(0, 1)
    cos = torch.nn.functional.cosine_similarity(
        out_g.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999
    assert (out_g.float() - ref.float()).abs().max().item() <= 0.125

