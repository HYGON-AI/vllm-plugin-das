# SPDX-License-Identifier: Apache-2.0
"""Real-HCU Qwen4 FP8 QSA reader numerics, mixed split, and CUDAGraph parity."""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.getenv("VLLM036_HCU_TEST") != "1",
        reason="requires prepared HCU runtime",
    ),
]


def _device_fp8_dtype() -> tuple[str, torch.dtype]:
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch == "gfx936":
        return "fp8_e5m2", torch.float8_e5m2
    if arch == "gfx938":
        return "fp8_e4m3", torch.float8_e4m3fn
    raise AssertionError(f"Unsupported HCU architecture for Qwen4 FP8 QSA: {arch}")


def _populate_interleaved_kv(
    cache_dtype: str,
    fp8_torch_dtype: torch.dtype,
    num_blocks: int,
    block_size: int,
    head_size: int,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_cache_views import cache_views as _cache_views
    from vllm import _custom_ops as ops

    device = torch.device("cuda")
    total_tokens = num_blocks * block_size
    raw_kv = torch.empty((num_blocks, 1, block_size, 2 * head_size), dtype=torch.uint8, device=device)
    k_cache, v_cache = _cache_views(raw_kv, head_size)
    k_bf16 = torch.randn((total_tokens, 1, head_size), dtype=torch.bfloat16, device=device) * 0.5
    v_bf16 = torch.randn((total_tokens, 1, head_size), dtype=torch.bfloat16, device=device) * 0.5
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    if cache_dtype == "fp8_e5m2":
        reshape_and_cache_e5m2(k_bf16, v_bf16, k_cache, v_cache, slots, k_scale, v_scale)
    else:
        ops.reshape_and_cache_flash(
            k_bf16, v_bf16, k_cache, v_cache, slots, cache_dtype, k_scale, v_scale,
        )
    k_deq = (k_cache.view(fp8_torch_dtype).to(torch.float64) * k_scale.to(torch.float64)).reshape(
        total_tokens, head_size
    )
    v_deq = (v_cache.view(fp8_torch_dtype).to(torch.float64) * v_scale.to(torch.float64)).reshape(
        total_tokens, head_size
    )
    return k_cache, v_cache, k_deq, v_deq


@pytest.mark.parametrize("heads", [8, 12])
@pytest.mark.parametrize("rows", [8, 512])
@torch.inference_mode()
def test_paged_selector_feeds_both_readers(rows, heads):
    """Exercise Qwen3.8 Flash Next and Qwen4's two-stage QSA contract."""
    from flash_attn import (
        qsa_paged_select_tokens_func,
        sparse_gqa_paged_attn_fp8_func,
        sparse_gqa_paged_attn_func,
    )

    _, fp8 = _device_fp8_dtype()
    torch.manual_seed(452)
    device = "cuda"
    bf16 = torch.bfloat16
    # Different page sets and strides ensure index pages cannot be used as KV pages.
    lengths = torch.tensor([31, 2063], dtype=torch.int32, device=device)
    owners = torch.arange(rows, dtype=torch.int32, device=device) % 2
    positions = lengths[owners].long() - 1
    compressed_table = torch.arange(18, dtype=torch.int32, device=device).view(2, 9).flip(1)
    index_q = torch.rand(rows, 4, 128, dtype=bf16, device=device)
    compressed_k = torch.ones(18, 64, 1, 128, dtype=bf16, device=device)
    args = (index_q, compressed_k, compressed_table, owners, positions, lengths)
    indices = qsa_paged_select_tokens_func(
        *args, token_topk=2048, compress_ratio=4, deterministic=True,
    )
    assert indices.shape == (rows, 2051) and indices.dtype == torch.int32
    # Equal scores prefer the most recent groups. Include the incomplete tail.
    expected = (positions[:, None] - torch.arange(2051, device=device)).clamp_min(-1).int()
    assert torch.equal(indices, expected)
    assert torch.equal(indices, qsa_paged_select_tokens_func(*args, deterministic=True))
    # Default tie order is unspecified. Do not require deterministic ordering here.
    default = qsa_paged_select_tokens_func(*args)
    assert default.shape == indices.shape and default.dtype == indices.dtype
    assert torch.equal((default >= 0).sum(1), (expected >= 0).sum(1))
    assert ((default >= -1) & (default <= positions[:, None])).all()

    q = torch.randn(rows, heads, 256, dtype=bf16, device=device)
    k = torch.randn(66, 64, 1, 256, dtype=bf16, device=device) * 0.5
    v = torch.randn_like(k) * 0.5
    kv_table = torch.arange(66, dtype=torch.int32, device=device).view(2, 33).flip(1)
    k_scale = torch.tensor([0.375], dtype=torch.float32, device=device)
    v_scale = torch.tensor([1.25], dtype=torch.float32, device=device)
    k8, v8 = (k.float() / k_scale).to(fp8), (v.float() / v_scale).to(fp8)
    plain = sparse_gqa_paged_attn_func(q, k, v, indices, kv_table, owners)
    quant = sparse_gqa_paged_attn_fp8_func(
        q, k8, v8, indices, kv_table, owners, k_scale=k_scale, v_scale=v_scale,
    )
    for out, keys, values in (
        (plain, k, v),
        (quant, k8.float() * k_scale, v8.float() * v_scale),
    ):
        assert out.shape == q.shape and out.dtype == bf16
        assert torch.isfinite(out).all()
        for row in (0, 1, rows - 2, rows - 1):
            ids = expected[row][expected[row] >= 0].long()
            pages = kv_table[owners[row], ids // 64].long()
            loc = (pages, ids % 64, 0)
            scores = (q[row].double() @ keys[loc].double().T) / 16
            ref = (scores.softmax(-1) @ values[loc].double()).to(bf16)
            torch.testing.assert_close(out[row], ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("max_seq", [17, 512, 2048])
@torch.inference_mode()
def test_qwen4_fp8_trimmed_indices_and_g12_match_fp64(max_seq):
    from flash_attn import sparse_gqa_paged_attn_fp8_func

    torch.manual_seed(42 + max_seq)
    cache_dtype, fp8_torch_dtype = _device_fp8_dtype()
    device = torch.device("cuda")
    num_blocks, block_size, head_size = 48, 64, 256
    k_scale = torch.tensor(0.375, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.25, dtype=torch.float32, device=device)
    k_cache, v_cache, k_deq, v_deq = _populate_interleaved_kv(
        cache_dtype, fp8_torch_dtype, num_blocks, block_size, head_size, k_scale, v_scale,
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)

    rows = 16
    q = torch.randn((rows, 8, head_size), dtype=torch.bfloat16, device=device)
    idx_full = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    idx_full[:, :max_seq] = torch.arange(max_seq, dtype=torch.int32, device=device)
    width = min(((max_seq + 15) // 16) * 16, 2051)
    idx_trim = idx_full[:, :width]
    t2r = torch.zeros(rows, dtype=torch.int32, device=device)

    out_g8 = torch.empty_like(q)
    sparse_gqa_paged_attn_fp8_func(
        q, k_cache, v_cache, idx_trim, block_table, t2r, out=out_g8,
        k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
    )
    q12 = torch.nn.functional.pad(q, (0, 0, 0, 4))
    out_g12 = torch.empty_like(q12)
    sparse_gqa_paged_attn_fp8_func(
        q12, k_cache, v_cache, idx_trim, block_table, t2r, out=out_g12,
        k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
    )

    scores = torch.matmul(q[0].to(torch.float64), k_deq[:max_seq].T) * (head_size ** -0.5)
    ref0 = torch.matmul(torch.softmax(scores, dim=-1), v_deq[:max_seq]).to(torch.bfloat16)
    torch.testing.assert_close(out_g8[0], ref0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_g12[0, :8], ref0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_g12[:, :8], out_g8, rtol=1e-2, atol=1e-2)


@torch.inference_mode()
def test_qwen4_fp8_mixed_split_and_cudagraph_changed_input_replay():
    from flash_attn import sparse_gqa_paged_attn_fp8_func

    torch.manual_seed(1337)
    cache_dtype, fp8_torch_dtype = _device_fp8_dtype()
    device = torch.device("cuda")
    num_blocks, block_size, head_size = 64, 64, 256
    k_scale = torch.tensor(0.375, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.25, dtype=torch.float32, device=device)
    k_cache, v_cache, k_deq, v_deq = _populate_interleaved_kv(
        cache_dtype, fp8_torch_dtype, num_blocks, block_size, head_size, k_scale, v_scale,
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0).repeat(2, 1)

    # 1. Mixed-prefill G8 prefix + G12 suffix split parity vs single G8 call.
    n_prefix, n_suffix = 5, 512
    n_total = n_prefix + n_suffix
    q_mix = torch.randn((n_total, 8, head_size), dtype=torch.bfloat16, device=device)
    idx_mix = torch.full((n_total, 2051), -1, dtype=torch.int32, device=device)
    idx_mix[:n_prefix, :2048] = torch.arange(2048, dtype=torch.int32, device=device)
    for i in range(n_suffix):
        valid = min(1536 + i, 2048)
        idx_mix[n_prefix + i, :valid] = torch.arange(valid, dtype=torch.int32, device=device)
    t2r_mix = torch.cat([
        torch.zeros(n_prefix, dtype=torch.int32, device=device),
        torch.ones(n_suffix, dtype=torch.int32, device=device),
    ])

    out_ref = torch.empty_like(q_mix)
    sparse_gqa_paged_attn_fp8_func(
        q_mix, k_cache, v_cache, idx_mix, block_table, t2r_mix, out=out_ref,
        k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
    )
    out_split = torch.empty_like(q_mix)
    sparse_gqa_paged_attn_fp8_func(
        q_mix[:n_prefix], k_cache, v_cache, idx_mix[:n_prefix], block_table, t2r_mix[:n_prefix],
        out=out_split[:n_prefix], k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
    )
    q_suf = torch.nn.functional.pad(q_mix[n_prefix:], (0, 0, 0, 4))
    o_suf = torch.empty_like(q_suf)
    sparse_gqa_paged_attn_fp8_func(
        q_suf, k_cache, v_cache, idx_mix[n_prefix:], block_table, t2r_mix[n_prefix:],
        out=o_suf, k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
    )
    out_split[n_prefix:].copy_(o_suf[:, :8])
    # G8 rounding differs between 5 and 517 rows. Require exact
    # repeatability for the same shape, then check both launches against
    # the actual FP8 bytes with FP64 accumulation. For this seeded prefix
    # the absolute budget is one BF16 step at 1/32.
    prefix = torch.empty_like(q_mix[:n_prefix])
    sparse_gqa_paged_attn_fp8_func(
        q_mix[:n_prefix], k_cache, v_cache, idx_mix[:n_prefix], block_table,
        t2r_mix[:n_prefix], out=prefix, k_scale=k_scale, v_scale=v_scale,
        kv_cache_dtype=cache_dtype,
    )
    torch.testing.assert_close(out_split[:n_prefix], prefix, rtol=0, atol=0)
    scores = q_mix[:n_prefix].double() @ k_deq[:2048].T * head_size**-0.5
    reference = torch.softmax(scores, dim=-1) @ v_deq[:2048]
    for result in (out_split, out_ref):
        torch.testing.assert_close(result[:n_prefix].double(), reference, rtol=0, atol=2**-12)
    torch.testing.assert_close(out_split[:n_prefix], out_ref[:n_prefix], rtol=0, atol=2**-12)
    torch.testing.assert_close(out_split[n_prefix:], out_ref[n_prefix:], rtol=1e-2, atol=1e-2)

    # 2. Bounded decode G12 CUDAGraph capture + 5 changed-input replays.
    rows = 16
    q_buf = torch.randn((rows, 8, head_size), dtype=torch.bfloat16, device=device)
    idx_buf = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    idx_buf[:, :512] = torch.arange(512, dtype=torch.int32, device=device)
    t2r_buf = torch.zeros(rows, dtype=torch.int32, device=device)
    out_buf = torch.empty_like(q_buf)

    def run_g12():
        q12 = torch.nn.functional.pad(q_buf, (0, 0, 0, 4))
        o12 = torch.empty_like(q12)
        sparse_gqa_paged_attn_fp8_func(
            q12, k_cache, v_cache, idx_buf, block_table, t2r_buf, out=o12,
            k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
        )
        out_buf.copy_(o12[:, :8])

    run_g12()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_g12()

    for step in range(5):
        q_buf.copy_(torch.randn_like(q_buf))
        valid = 256 + step * 320
        idx_buf.fill_(-1)
        idx_buf[:, :valid] = torch.arange(valid, dtype=torch.int32, device=device)
        out_buf.zero_()
        graph.replay()
        eager_ref = torch.empty_like(q_buf)
        sparse_gqa_paged_attn_fp8_func(
            q_buf, k_cache, v_cache, idx_buf, block_table, t2r_buf, out=eager_ref,
            k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
        )
        torch.testing.assert_close(out_buf, eager_ref, rtol=1e-2, atol=1e-2)
