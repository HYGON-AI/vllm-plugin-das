# SPDX-License-Identifier: Apache-2.0
"""Real-HCU Qwen4 FP8 QSA reader numerics, mixed split, and CUDAGraph parity."""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.getenv("VLLM033_HCU_TEST") != "1",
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
    from hcu_vllm_das.attention.qwen4_qsa import _cache_views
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
    k_cache, v_cache, _, _ = _populate_interleaved_kv(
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
    torch.testing.assert_close(out_split[:n_prefix], out_ref[:n_prefix], rtol=1e-2, atol=1e-2)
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


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(16, 2), (8, 1)])
@pytest.mark.parametrize("max_seq", [17, 512, 2048])
@torch.inference_mode()
def test_qwen4_fp8_native_g8_trimmed_indices_and_fp64(num_q_heads, num_kv_heads, max_seq):
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_qsa import _cache_views
    from vllm import _custom_ops as ops

    torch.manual_seed(100 + num_q_heads * 10 + max_seq)
    cache_dtype, fp8_torch_dtype = _device_fp8_dtype()
    device = torch.device("cuda")
    num_blocks, block_size, head_size = 48, 64, 256
    total_tokens = num_blocks * block_size
    k_scale = torch.tensor(0.375, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.25, dtype=torch.float32, device=device)

    raw_kv = torch.empty(
        (num_blocks, num_kv_heads, block_size, 2 * head_size), dtype=torch.uint8, device=device,
    )
    k_cache, v_cache = _cache_views(raw_kv, head_size)
    k_bf16 = torch.randn((total_tokens, num_kv_heads, head_size), dtype=torch.bfloat16, device=device) * 0.5
    v_bf16 = torch.randn((total_tokens, num_kv_heads, head_size), dtype=torch.bfloat16, device=device) * 0.5
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    if cache_dtype == "fp8_e5m2":
        reshape_and_cache_e5m2(k_bf16, v_bf16, k_cache, v_cache, slots, k_scale, v_scale)
    else:
        ops.reshape_and_cache_flash(
            k_bf16, v_bf16, k_cache, v_cache, slots, cache_dtype, k_scale, v_scale,
        )
    k_deq = (k_cache.view(fp8_torch_dtype).to(torch.float64) * k_scale.to(torch.float64)).reshape(
        total_tokens, num_kv_heads, head_size,
    )
    v_deq = (v_cache.view(fp8_torch_dtype).to(torch.float64) * v_scale.to(torch.float64)).reshape(
        total_tokens, num_kv_heads, head_size,
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)

    rows = 16
    q = torch.randn((rows, num_q_heads, head_size), dtype=torch.bfloat16, device=device)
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

    group = num_q_heads // num_kv_heads
    for kv_h in range(num_kv_heads):
        q_grp = q[0, kv_h * group:(kv_h + 1) * group].to(torch.float64)
        scores = torch.matmul(q_grp, k_deq[:max_seq, kv_h].T) * (head_size ** -0.5)
        ref = torch.matmul(torch.softmax(scores, dim=-1), v_deq[:max_seq, kv_h]).to(torch.bfloat16)
        torch.testing.assert_close(out_g8[0, kv_h * group:(kv_h + 1) * group], ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(16, 2), (8, 1)])
@torch.inference_mode()
def test_qwen4_fp8_native_g8_cudagraph_changed_input_replay(num_q_heads, num_kv_heads):
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_qsa import _cache_views
    from vllm import _custom_ops as ops

    torch.manual_seed(2026 + num_q_heads)
    cache_dtype, _ = _device_fp8_dtype()
    device = torch.device("cuda")
    num_blocks, block_size, head_size = 64, 64, 256
    total_tokens = num_blocks * block_size
    k_scale = torch.tensor(0.375, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.25, dtype=torch.float32, device=device)

    raw_kv = torch.empty(
        (num_blocks, num_kv_heads, block_size, 2 * head_size), dtype=torch.uint8, device=device,
    )
    k_cache, v_cache = _cache_views(raw_kv, head_size)
    k_bf16 = torch.randn((total_tokens, num_kv_heads, head_size), dtype=torch.bfloat16, device=device) * 0.5
    v_bf16 = torch.randn((total_tokens, num_kv_heads, head_size), dtype=torch.bfloat16, device=device) * 0.5
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    if cache_dtype == "fp8_e5m2":
        reshape_and_cache_e5m2(k_bf16, v_bf16, k_cache, v_cache, slots, k_scale, v_scale)
    else:
        ops.reshape_and_cache_flash(
            k_bf16, v_bf16, k_cache, v_cache, slots, cache_dtype, k_scale, v_scale,
        )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)

    rows = 16
    q_buf = torch.randn((rows, num_q_heads, head_size), dtype=torch.bfloat16, device=device)
    idx_buf = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    idx_buf[:, :512] = torch.arange(512, dtype=torch.int32, device=device)
    t2r_buf = torch.zeros(rows, dtype=torch.int32, device=device)
    out_buf = torch.empty_like(q_buf)

    def run_native_g8():
        sparse_gqa_paged_attn_fp8_func(
            q_buf, k_cache, v_cache, idx_buf, block_table, t2r_buf, out=out_buf,
            k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
        )

    # Warmup and capture on the exact same native G8 path.
    run_native_g8()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_native_g8()

    for step in range(5):
        q_buf.copy_(torch.randn_like(q_buf))
        valid = 256 + step * 320
        idx_buf.fill_(-1)
        idx_buf[:, :valid] = torch.arange(valid, dtype=torch.int32, device=device)
        k_scale.fill_(0.25 + 0.125 * step)
        v_scale.fill_(0.75 + 0.25 * step)
        out_buf.zero_()
        graph.replay()
        eager_ref = torch.empty_like(q_buf)
        sparse_gqa_paged_attn_fp8_func(
            q_buf, k_cache, v_cache, idx_buf, block_table, t2r_buf, out=eager_ref,
            k_scale=k_scale, v_scale=v_scale, kv_cache_dtype=cache_dtype,
        )
        torch.testing.assert_close(out_buf, eager_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("text", [True, False])
@torch.inference_mode()
def test_unfused_qsa_split_group_history(text):
    """A 1-D decode can follow either a text or a multi-axis prefix."""
    from types import SimpleNamespace

    from hcu_vllm_das.attention.qwen4_qsa import _update_and_compress

    device = torch.device("cuda")
    buf = torch.zeros((2, 8, 1, 140), dtype=torch.bfloat16, device=device)
    keys = buf[..., :128]
    ring = buf[..., 128:].view(torch.int64)
    # Group [32..35] begins at ring offset 0 of nonzero block 1.
    keys[1, :2] = 2
    history = [-1, 9999, -2] if text else [32, 37, 43]
    ring[1, 0, 0] = torch.tensor(history, device=device)
    out = torch.zeros((2, 4, 1, 128), dtype=keys.dtype, device=device)
    positions = torch.tensor([34, 35], device=device)
    raw = SimpleNamespace(
        num_actual_tokens=2, logical_positions=positions,
        slot_mapping=torch.tensor([10, 11], device=device),
        token_to_req=torch.zeros(2, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32, device=device),
        block_table=torch.tensor([[1]], dtype=torch.int32, device=device),
    )
    compressed = SimpleNamespace(slot_mapping=torch.tensor([-1, 4], device=device))

    def check_before_lookup(pooled, first):
        assert first[1].tolist() == ([32] * 3 if text else history)
        return pooled

    indexer = SimpleNamespace(
        _hcu_unfused_text_only=text, compress_ratio=4,
        raw_key_cache=SimpleNamespace(key_cache=keys, rope_position_cache=ring),
        compressed_key_cache=SimpleNamespace(kv_cache=out),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(64, 64, device=device)),
        normalize_compressed_keys=check_before_lookup,
    )
    current = torch.full((2, 1, 128), 4, dtype=keys.dtype, device=device)
    _update_and_compress(indexer, current, positions, raw, compressed)
    assert (out[1, 0] == 3).all()
    assert torch.equal(keys[1, 2:4], current)
    assert torch.equal(ring[1, 2:4, 0], positions[:, None].expand(-1, 3))
