# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU numerics and Graph replay tests for GDN decode."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
import torch

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

from hcu_vllm_das import gdn_backend, gdn_decode

pytestmark = pytest.mark.hcu


@pytest.fixture(autouse=True)
def reset_gdn_decode_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_installing", False)
    monkeypatch.setattr(gdn_decode, "_failure", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_decode_mtp3_numerics_null_slot_and_changed_input_graph(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen_mod

    device = torch.device("cuda")
    torch.manual_seed(123)
    # Qwen3.5-35B-A3B TP2 geometry: K_heads=8, V_heads=16, D=128
    # MTP3: 4 tokens per sequence, batch=3 with row 2 being a NULL_BLOCK_ID=0 padding row.
    batch = 3
    q_len = 4
    total_tokens = batch * q_len
    num_slots = 16

    A_log = torch.randn((16,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((16,), dtype=torch.bfloat16, device=device) * 0.1
    a = torch.randn((total_tokens, 16), dtype=torch.bfloat16, device=device) * 0.2
    b = torch.randn((total_tokens, 16), dtype=torch.bfloat16, device=device) * 0.2
    q = torch.randn((1, total_tokens, 8, 128), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((1, total_tokens, 8, 128), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((1, total_tokens, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    cu_seqlens = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=device)
    # 2D state indices [batch, q_len]: seq 0 -> [1,2,3,4], seq 1 -> [5,6,7,8], seq 2 -> NULL [0,0,0,0]
    state_indices = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]], dtype=torch.int32, device=device
    )
    num_accepted = torch.tensor([2, 3, 1], dtype=torch.int32, device=device)

    base_state = torch.randn((num_slots, 16, 128, 128), dtype=torch.float32, device=device) * 0.1
    # Place distinct canary in reserved NULL_BLOCK_ID=0 slot.
    canary = torch.full((16, 128, 128), 3.75, dtype=torch.float32, device=device)
    base_state[0].copy_(canary)

    orig_sigmoid = qwen_mod.fused_sigmoid_gating_delta_rule_update
    orig_recurrent = qwen_mod.fused_recurrent_gated_delta_rule_packed_decode

    ref_state = base_state.clone()
    ref_out, _ = orig_sigmoid(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=ref_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    try:
        assert gdn_decode.install()
        # 1. Eager parity check
        cand_state = base_state.clone()
        cand_out, _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=cand_state, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        # Reserved slot 0 MUST remain untouched!
        torch.testing.assert_close(cand_state[0], canary, atol=0.0, rtol=0.0)
        # Active sequences (tokens 0..7) & active state slots 1..8 must match official Triton.
        assert cand_out[:, :8].abs().max().item() > 0.01
        torch.testing.assert_close(cand_out[:, :8], ref_out[:, :8], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_state[1:9], ref_state[1:9], atol=2e-2, rtol=2e-2)

        # 2. CUDA/HIP Graph capture + changed-input replay
        g_q = q.clone()
        g_k = k.clone()
        g_v = v.clone()
        g_state = base_state.clone()
        # Warmup before capture
        _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=g_q, k=g_k, v=g_v,
            initial_state=g_state, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        g_state.copy_(base_state)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out, _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
                A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=g_q, k=g_k, v=g_v,
                initial_state=g_state, inplace_final_state=True,
                cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
                num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
            )
        # Replay with completely different inputs!
        new_q = torch.randn_like(q) * 0.25
        new_k = torch.randn_like(k) * 0.25
        new_v = torch.randn_like(v) * 0.25
        g_q.copy_(new_q)
        g_k.copy_(new_k)
        g_v.copy_(new_v)
        g_state.copy_(base_state)
        graph.replay()
        torch.cuda.synchronize()

        ref_state2 = base_state.clone()
        ref_out2, _ = orig_sigmoid(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=new_q, k=new_k, v=new_v,
            initial_state=ref_state2, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(g_state[0], canary, atol=0.0, rtol=0.0)
        torch.testing.assert_close(g_out[:, :8], ref_out2[:, :8], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_state[1:9], ref_state2[1:9], atol=2e-2, rtol=2e-2)
    finally:
        qwen_mod.fused_sigmoid_gating_delta_rule_update = orig_sigmoid
        qwen_mod.fused_recurrent_gated_delta_rule_packed_decode = orig_recurrent
        gdn_decode._installed = None
