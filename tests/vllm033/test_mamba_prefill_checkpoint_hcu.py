# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real-HCU GPU verification for GDN/PLE internal prefill checkpoints."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.getenv("VLLM033_HCU_TEST") != "1",
        reason="requires prepared HCU runtime",
    ),
]


def _make_gdn_varlen_inputs(
    lengths: tuple[int, ...] = (193, 129, 71),
    heads: int = 4,
    key_heads: int = 2,
    head_dim: int = 128,
    input_dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    seed: int = 20261208,
):
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    torch.manual_seed(seed)
    device = torch.device("cuda")
    total = sum(lengths)
    q = torch.randn(1, total, key_heads, head_dim, device=device, dtype=input_dtype) * 0.05
    k = torch.randn(1, total, key_heads, head_dim, device=device, dtype=input_dtype) * 0.05
    v = torch.randn(1, total, heads, head_dim, device=device, dtype=input_dtype) * 0.05
    # Negative decay gates and sigmoid betas matching GDN prefill ranges.
    g = -torch.rand(1, total, heads, device=device, dtype=torch.float32) * 0.02
    beta = torch.sigmoid(
        torch.randn(1, total, heads, device=device, dtype=torch.float32)
    )
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device=device,
        dtype=torch.int32,
    )
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)
    initial_state = (
        torch.randn(
            len(lengths), heads, head_dim, head_dim, device=device, dtype=state_dtype
        )
        * 0.02
    )
    return dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        lengths=lengths,
    )


def _run_core_single_seq(
    inputs: dict,
    *,
    start: int,
    end: int,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
):
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )

    length = end - start
    cu = torch.tensor([0, length], device=initial_state.device, dtype=torch.int32)
    return fla_chunk_gated_delta_rule(
        q=inputs["q"][:, start:end].contiguous(),
        k=inputs["k"][:, start:end].contiguous(),
        v=inputs["v"][:, start:end].contiguous(),
        g=inputs["g"][:, start:end].contiguous(),
        beta=inputs["beta"][:, start:end].contiguous(),
        initial_state=initial_state.contiguous(),
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


@torch.inference_mode()
def test_aiter_checkpoint_kernel_discovered_and_selected_by_auto():
    from importlib.metadata import entry_points

    from hcu_vllm_das import mamba_prefill_checkpoint as ckpt

    ckpt.aiter_checkpoint_kernel.cache_clear()
    kernel = ckpt.aiter_checkpoint_kernel()
    assert kernel is not None
    assert kernel.__module__ == "aiter.ops.fla"
    assert kernel.__name__ == "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64"

    device = torch.device("cuda")
    k = torch.zeros((1, 64, 2, 128), device=device, dtype=torch.bfloat16)
    v = torch.zeros((1, 64, 4, 128), device=device, dtype=torch.bfloat16)
    g = torch.zeros((1, 64, 4), device=device, dtype=torch.float32)
    assert ckpt._resolve_checkpoint_backend("auto", k=k, v=v, g=g) == "aiter"

    discovered = {ep.name for ep in entry_points(group="hcu_adapter.extensions")}
    assert "das_hcu_mamba_checkpoint" in discovered
    assert "das_hcu_prefill_dp" in discovered


@pytest.mark.parametrize("backend", ["auto", "aiter", "triton"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gdn_checkpoint_chunk_numerics_isolation_and_resume(
    monkeypatch, backend: str, state_dtype: torch.dtype, input_dtype: torch.dtype
):
    from hcu_vllm_das import mamba_prefill_checkpoint as ckpt
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    ckpt.aiter_checkpoint_kernel.cache_clear()
    inputs = _make_gdn_varlen_inputs(
        input_dtype=input_dtype,
        state_dtype=state_dtype,
    )
    device = inputs["q"].device
    num_slots = 7
    sentinel = 7.25
    state_pool = torch.full(
        (num_slots, 4, 128, 128), sentinel, device=device, dtype=state_dtype
    )

    # Seq 0 -> offset 128 -> slot 3; Seq 1 -> offset 64 -> slot 5;
    # Seq 2 -> offset 0 -> NULL_BLOCK_ID (slot 0, must remain untouched).
    offsets = torch.tensor([128, 64, 0], device=device, dtype=torch.int32)
    state_indices = torch.tensor([3, 5, NULL_BLOCK_ID], device=device, dtype=torch.int64)
    meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=offsets,
        state_indices=state_indices,
        offsets=[128, 64, 0],
    )

    scatter_launches = 0
    if backend == "auto" and state_dtype == torch.float32:
        orig_scatter = ckpt._store_recurrent_checkpoint

        class CountingScatter:
            def __getitem__(self, grid):
                nonlocal scatter_launches
                scatter_launches += 1
                return orig_scatter[grid]

        monkeypatch.setattr(ckpt, "_store_recurrent_checkpoint", CountingScatter())

    out, final_state = ckpt.checkpoint_chunk(
        checkpoint=meta,
        state=state_pool,
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        initial_state=inputs["initial_state"],
        output_final_state=True,
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        chunk_offsets=inputs["chunk_offsets"],
        use_qk_l2norm_in_kernel=False,
        checkpoint_backend=backend,
    )

    if backend == "auto" and state_dtype == torch.float32:
        assert scatter_launches == 0, "FP32 auto backend must write checkpoints directly via AITER"

    ref_out, ref_final = fla_chunk_gated_delta_rule(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        initial_state=inputs["initial_state"],
        output_final_state=True,
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        chunk_offsets=inputs["chunk_offsets"],
        use_qk_l2norm_in_kernel=False,
    )

    out_tol = 2e-2 if input_dtype == torch.bfloat16 else 5e-3
    state_tol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out, ref_out, rtol=out_tol, atol=out_tol)
    torch.testing.assert_close(
        final_state.float(), ref_final.float(), rtol=state_tol, atol=state_tol
    )

    # Untargeted slots (including NULL_BLOCK_ID=0) must remain bit-for-bit untouched.
    for slot in (NULL_BLOCK_ID, 1, 2, 4, 6):
        torch.testing.assert_close(
            state_pool[slot],
            torch.full_like(state_pool[slot], sentinel),
            rtol=0,
            atol=0,
        )

    # Check exported checkpoint state matches truncated prefix AND resumes accurately.
    starts = inputs["cu_seqlens"].tolist()
    for row, slot, offset in [(0, 3, 128), (1, 5, 64)]:
        bos, eos = starts[row], starts[row + 1]
        _, prefix_final = _run_core_single_seq(
            inputs,
            start=bos,
            end=bos + offset,
            initial_state=inputs["initial_state"][row : row + 1],
        )
        torch.testing.assert_close(
            state_pool[slot].float(),
            prefix_final[0].to(state_dtype).float(),
            rtol=state_tol,
            atol=state_tol,
        )

        # Resume suffix [bos + offset : eos] from exported checkpoint slot.
        resumed_out, resumed_final = _run_core_single_seq(
            inputs,
            start=bos + offset,
            end=eos,
            initial_state=state_pool[slot : slot + 1],
        )
        torch.testing.assert_close(
            resumed_out,
            ref_out[:, bos + offset : eos],
            rtol=out_tol,
            atol=out_tol,
        )
        torch.testing.assert_close(
            resumed_final[0].float(),
            ref_final[row].float(),
            rtol=state_tol,
            atol=state_tol,
        )


@torch.inference_mode()
def test_gdn_and_ple_conv_checkpoint_export_on_gpu():
    from hcu_vllm_das import mamba_prefill_checkpoint as ckpt
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    torch.manual_seed(99)
    device = torch.device("cuda")

    # 1. GDN conv history export (window=3, conv_state [slots, dim, 3]).
    dim = 64
    raw = torch.randn(320, dim, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 192, 320], device=device, dtype=torch.int32)
    sentinel = -3.5
    conv_state = torch.full((6, dim, 3), sentinel, device=device, dtype=torch.bfloat16)
    meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([128, 64], device=device, dtype=torch.int32),
        state_indices=torch.tensor([2, NULL_BLOCK_ID], device=device, dtype=torch.int64),
        offsets=[128, 64],
    )
    ckpt.export_conv(meta, raw, conv_state, cu, window=3)

    expected_slot2 = raw[128 - 3 : 128].transpose(0, 1)
    torch.testing.assert_close(conv_state[2], expected_slot2, rtol=0, atol=0)
    for slot in (NULL_BLOCK_ID, 1, 3, 4, 5):
        torch.testing.assert_close(
            conv_state[slot],
            torch.full_like(conv_state[slot], sentinel),
            rtol=0,
            atol=0,
        )

    # 2. PLE conv history export (window=8) with non-contiguous token_indices map
    #    (simulating mixed spec + non-spec batch).
    total_batch_tokens = 260
    non_spec_tokens = 192
    ple_raw = torch.randn(total_batch_tokens, dim, device=device, dtype=torch.bfloat16)
    # Place non-spec tokens at strided positions inside the mixed batch.
    token_map = torch.arange(10, 10 + non_spec_tokens, device=device, dtype=torch.int64)
    ple_cu = torch.tensor([0, 128, 192], device=device, dtype=torch.int32)
    ple_state = torch.full((5, dim, 8), sentinel, device=device, dtype=torch.bfloat16)
    ple_meta = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([64, 0], device=device, dtype=torch.int32),
        state_indices=torch.tensor([4, 1], device=device, dtype=torch.int64),
        offsets=[64, 0],
    )
    ckpt.export_conv(
        ple_meta,
        ple_raw,
        ple_state,
        ple_cu,
        window=8,
        token_indices=token_map,
    )
    expected_ple_idx = token_map[64 - 8 : 64]
    expected_ple = ple_raw[expected_ple_idx].transpose(0, 1)
    torch.testing.assert_close(ple_state[4], expected_ple, rtol=0, atol=0)
    for slot in (NULL_BLOCK_ID, 1, 2, 3):
        torch.testing.assert_close(
            ple_state[slot],
            torch.full_like(ple_state[slot], sentinel),
            rtol=0,
            atol=0,
        )


@torch.inference_mode()
def test_gdn_patched_forward_reused_resumed_slot_exports_after_conv_and_resumes(
    monkeypatch,
):
    """Verify reused private resumed slot supplies initial conv+ssm state BEFORE
    being overwritten by the interior checkpoint, and resumes accurately."""
    from hcu_vllm_das import mamba_prefill_checkpoint as ckpt
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_MAMBA_PREFILL_CHECKPOINT", "1")
    monkeypatch.setenv("VLLM_HCU_GDN_CHECKPOINT_BACKEND", "auto")
    ckpt.aiter_checkpoint_kernel.cache_clear()

    torch.manual_seed(2026)
    device = torch.device("cuda")
    seq_len = 160
    ckpt_offset = 128
    k_heads, v_heads, head_dim = 2, 4, 128
    q_dim = k_heads * head_dim
    k_dim = k_heads * head_dim
    v_dim = v_heads * head_dim
    conv_dim = q_dim + k_dim + v_dim
    conv_kernel = 4
    window = conv_kernel - 1

    # Shared initial conv + recurrent state before the 160-token continuation chunk.
    init_conv = torch.randn(conv_dim, window, device=device, dtype=torch.bfloat16) * 0.2
    init_ssm = torch.randn(v_heads, head_dim, head_dim, device=device, dtype=torch.float32) * 0.02
    raw_qkv = torch.randn(seq_len, conv_dim, device=device, dtype=torch.bfloat16) * 0.1
    conv_w = torch.randn(conv_dim, conv_kernel, device=device, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn(conv_dim, device=device, dtype=torch.bfloat16) * 0.05
    g = -torch.rand(1, seq_len, v_heads, device=device, dtype=torch.float32) * 0.02
    beta = torch.sigmoid(torch.randn(1, seq_len, v_heads, device=device, dtype=torch.float32))
    cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

    # Reuse slot 2 as BOTH initial state slot AND checkpoint destination slot!
    reused_slot = 2
    conv_pool = torch.zeros(5, conv_dim, window, device=device, dtype=torch.bfloat16)
    conv_pool[reused_slot].copy_(init_conv)
    ssm_pool = torch.zeros(5, v_heads, head_dim, head_dim, device=device, dtype=torch.float32)
    ssm_pool[reused_slot].copy_(init_ssm)

    meta = SimpleNamespace(
        num_prefills=1,
        flashinfer_checkpoint_plan=None,
        non_spec_query_start_loc=cu,
        checkpoint=MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor([ckpt_offset], device=device, dtype=torch.int32),
            state_indices=torch.tensor([reused_slot], device=device, dtype=torch.int64),
            offsets=[ckpt_offset],
        ),
    )

    class MiniGDN:
        prefix = "gdn0"
        conv_kernel_size = conv_kernel
        gdn_prefill_backend = "triton"
        head_k_dim = head_dim
        head_v_dim = head_dim

        def __init__(self):
            self.kv_cache = (conv_pool, ssm_pool)

        def get_prefill_checkpoint_alignment(self):
            return None

        def get_kv_cache_spec(self, vllm_config):
            return None

        def _forward_core(self):
            conv_out = gdn_mod.causal_conv1d_fn(
                raw_qkv.transpose(0, 1).contiguous(),
                conv_w,
                conv_b,
                activation="silu",
                conv_states=conv_pool,
                has_initial_state=torch.tensor([True], device=device),
                cache_indices=torch.tensor([reused_slot], device=device, dtype=torch.int32),
                query_start_loc=cu,
            ).transpose(0, 1)
            q_t, k_t, v_t = torch.split(conv_out, [q_dim, k_dim, v_dim], dim=-1)
            q_t = q_t.view(1, seq_len, k_heads, head_dim)
            k_t = k_t.view(1, seq_len, k_heads, head_dim)
            v_t = v_t.view(1, seq_len, v_heads, head_dim)
            initial = ssm_pool[torch.tensor([reused_slot], device=device)].clone()
            return gdn_mod.fla_chunk_gated_delta_rule(
                q=q_t,
                k=k_t,
                v=v_t,
                g=g,
                beta=beta,
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
            )

    gdn_mod = SimpleNamespace(
        QwenGatedDeltaNetAttention=MiniGDN,
        causal_conv1d_fn=causal_conv1d_fn,
        fla_chunk_gated_delta_rule=fla_chunk_gated_delta_rule,
        get_forward_context=lambda: SimpleNamespace(attn_metadata={"gdn0": meta}),
    )
    assert ckpt.patch_gdn(gdn_mod) is True

    full_out, full_final = MiniGDN()._forward_core()

    # Independent unpatched reference starting from the same (init_conv, init_ssm)
    # proves causal_conv1d_fn consumed init_conv BEFORE export_conv overwrote reused_slot.
    ref_conv_pool = torch.zeros_like(conv_pool)
    ref_conv_pool[1].copy_(init_conv)
    ref_conv_out = causal_conv1d_fn(
        raw_qkv.transpose(0, 1).contiguous(),
        conv_w,
        conv_b,
        activation="silu",
        conv_states=ref_conv_pool,
        has_initial_state=torch.tensor([True], device=device),
        cache_indices=torch.tensor([1], device=device, dtype=torch.int32),
        query_start_loc=cu,
    ).transpose(0, 1)
    rq, rk, rv = torch.split(ref_conv_out, [q_dim, k_dim, v_dim], dim=-1)
    ref_full_out, ref_full_final = fla_chunk_gated_delta_rule(
        q=rq.view(1, seq_len, k_heads, head_dim),
        k=rk.view(1, seq_len, k_heads, head_dim),
        v=rv.view(1, seq_len, v_heads, head_dim),
        g=g,
        beta=beta,
        initial_state=init_ssm.unsqueeze(0).contiguous(),
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )
    torch.testing.assert_close(full_out, ref_full_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(full_final, ref_full_final, rtol=5e-3, atol=5e-3)

    # Check conv checkpoint in reused_slot equals raw_qkv[ckpt_offset - window : ckpt_offset].T
    torch.testing.assert_close(
        conv_pool[reused_slot],
        raw_qkv[ckpt_offset - window : ckpt_offset].transpose(0, 1),
        rtol=0,
        atol=0,
    )

    # Now resume tail [ckpt_offset : seq_len] from the exported (conv_pool[reused_slot], ssm_pool[reused_slot])!
    tail_len = seq_len - ckpt_offset
    tail_cu = torch.tensor([0, tail_len], device=device, dtype=torch.int32)
    tail_conv_pool = conv_pool.clone()
    tail_conv_out = causal_conv1d_fn(
        raw_qkv[ckpt_offset:].transpose(0, 1).contiguous(),
        conv_w,
        conv_b,
        activation="silu",
        conv_states=tail_conv_pool,
        has_initial_state=torch.tensor([True], device=device),
        cache_indices=torch.tensor([reused_slot], device=device, dtype=torch.int32),
        query_start_loc=tail_cu,
    ).transpose(0, 1)
    tq, tk, tv = torch.split(tail_conv_out, [q_dim, k_dim, v_dim], dim=-1)
    resumed_out, resumed_final = fla_chunk_gated_delta_rule(
        q=tq.view(1, tail_len, k_heads, head_dim),
        k=tk.view(1, tail_len, k_heads, head_dim),
        v=tv.view(1, tail_len, v_heads, head_dim),
        g=g[:, ckpt_offset:].contiguous(),
        beta=beta[:, ckpt_offset:].contiguous(),
        initial_state=ssm_pool[reused_slot : reused_slot + 1].contiguous(),
        output_final_state=True,
        cu_seqlens=tail_cu,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(
        resumed_out, full_out[:, ckpt_offset:], rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(
        resumed_final, full_final, rtol=5e-3, atol=5e-3
    )
