# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU numerics and Graph replay tests for GDN prefill."""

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

from hcu_vllm_das import gdn_backend, gdn_prefill

pytestmark = pytest.mark.hcu


@pytest.fixture(autouse=True)
def reset_gdn_prefill_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_installing", False)
    monkeypatch.setattr(gdn_prefill, "_failure", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    gdn_backend.reset_captured_prefill_config()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_PREFILL_BACKEND", raising=False)


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_prefill_matches_official_triton_with_nonzero_row0_state(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.third_party.flash_linear_attention.ops import chunk as chunk_mod
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    device = torch.device("cuda")
    torch.manual_seed(42)
    # Qwen3.5-35B-A3B TP2 geometry: K_heads=8, V_heads=16, D=128
    # Two varlen sequences (lengths 96 and 80) with NONZERO row-0 initial_state!
    seqlens = [96, 80]
    total = sum(seqlens)
    cu_seqlens = torch.tensor([0, seqlens[0], total], dtype=torch.int32, device=device)
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)

    q = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand((1, total, 16), dtype=torch.float32, device=device) * 0.5
    beta = torch.sigmoid(torch.randn((1, total, 16), dtype=torch.bfloat16, device=device))
    init_state = torch.randn((2, 16, 128, 128), dtype=torch.float32, device=device) * 0.1
    assert init_state[0].abs().max().item() > 0.05

    # Reference: official Core FLA Triton (before HCU bindings).
    ref_out, ref_state = chunk_mod.chunk_gated_delta_rule(
        q, k, v, g, beta,
        initial_state=init_state.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", backend)
    orig_h = chunk_mod.chunk_gated_delta_rule_fwd_h
    orig_o = chunk_mod.chunk_fwd_o
    orig_w = chunk_mod.recompute_w_u_fwd
    try:
        assert gdn_prefill.install()
        cand_out, cand_state = chunk_mod.chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=init_state.clone(),
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=True,
        )
    finally:
        chunk_mod.chunk_gated_delta_rule_fwd_h = orig_h
        chunk_mod.chunk_fwd_o = orig_o
        chunk_mod.recompute_w_u_fwd = orig_w
        gdn_prefill._installed = None

    assert cand_out.abs().max().item() > 0.01
    torch.testing.assert_close(cand_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cand_state, ref_state, atol=2e-2, rtol=2e-2)
