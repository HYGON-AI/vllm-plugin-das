# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU numerics and Graph replay tests for GDN decode."""

from __future__ import annotations

import os
import json
from pathlib import Path
import sys

import pytest
import torch

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

from hcu_vllm_das import gdn_decode
from tests.vllm033.gdn_device_utils import (
    assert_executed, canonical_gdn_runtime, track_required_kernels,
)

pytestmark = pytest.mark.hcu


@pytest.fixture(autouse=True)
def reset_gdn_decode_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    with canonical_gdn_runtime():
        yield


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_decode_mtp3_numerics_null_slot_and_changed_input_graph(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    record_property,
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

    ref_state = base_state.clone()
    ref_out, _ = orig_sigmoid(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=ref_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    op = "fused_sigmoid_gating_delta_rule_update"
    counts = track_required_kernels(monkeypatch, backend, (op,))
    assert gdn_decode.install()
    identity = gdn_decode.compile_identity()
    assert f"{op}={backend}:" in identity, identity
    # 1. Eager parity check
    cand_state = base_state.clone()
    cand_out, _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=cand_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
    )
    assert_executed(counts)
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
    gdn_decode.check_health()
    record_property("requested_backend", backend)
    record_property("compile_identity", identity)
    record_property("native_calls", json.dumps(counts, sort_keys=True))


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_packed_decode_numerics_null_slot_and_changed_input_graph(
    monkeypatch: pytest.MonkeyPatch, backend: str, record_property,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen

    torch.manual_seed(456)
    device = torch.device("cuda")
    op = "fused_recurrent_gated_delta_rule_packed_decode"
    official = getattr(qwen, op)
    mixed = torch.randn((3, 4096), dtype=torch.bfloat16, device=device) * 0.2
    a = torch.randn((3, 16), dtype=torch.bfloat16, device=device) * 0.2
    b = torch.randn_like(a) * 0.2
    A_log = torch.randn((16,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((16,), dtype=torch.bfloat16, device=device) * 0.1
    indices = torch.tensor([2, 0, 3], dtype=torch.int32, device=device)
    state = torch.randn((8, 16, 128, 128), dtype=torch.float32, device=device) * 0.1
    state[0].fill_(3.75)
    valid = torch.tensor([0, 2], device=device)

    def run(function, x, local_a, local_b, local_state, out):
        return function(
            mixed_qkv=x, a=local_a, b=local_b, A_log=A_log, dt_bias=dt_bias,
            scale=128 ** -0.5, initial_state=local_state, out=out,
            ssm_state_indices=indices, use_qk_l2norm_in_kernel=True,
        )

    def reference(x, local_a, local_b):
        expected_state = state.clone()
        expected = torch.zeros((3, 1, 16, 128), dtype=torch.bfloat16, device=device)
        run(official, x, local_a, local_b, expected_state, expected)
        return expected, expected_state

    expected, expected_state = reference(mixed, a, b)
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    counts = track_required_kernels(monkeypatch, backend, (op,))
    assert gdn_decode.install()
    identity = gdn_decode.compile_identity()
    assert f"{op}={backend}:" in identity, identity
    kernel = getattr(qwen, op)
    actual_state = state.clone()
    actual = torch.zeros_like(expected)
    run(kernel, mixed, a, b, actual_state, actual)
    assert_executed(counts)
    assert actual[valid].abs().max().item() > 0.01
    torch.testing.assert_close(actual[valid], expected[valid], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_state, expected_state, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_state[0], state[0], atol=0, rtol=0)

    graph_x, graph_a, graph_b = mixed.clone(), a.clone(), b.clone()
    graph_state = state.clone()
    graph_out = torch.zeros_like(expected)
    run(kernel, graph_x, graph_a, graph_b, graph_state, graph_out)
    torch.cuda.synchronize()
    graph_state.copy_(state)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(kernel, graph_x, graph_a, graph_b, graph_state, graph_out)
    new_x, new_a, new_b = (torch.randn_like(t) * 0.25 for t in (mixed, a, b))
    graph_x.copy_(new_x)
    graph_a.copy_(new_a)
    graph_b.copy_(new_b)
    graph_state.copy_(state)
    graph.replay()
    torch.cuda.synchronize()
    count_before_reference = dict(counts)
    expected, expected_state = reference(new_x, new_a, new_b)
    assert counts == count_before_reference
    torch.testing.assert_close(graph_out[valid], expected[valid], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(graph_state, expected_state, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(graph_state[0], state[0], atol=0, rtol=0)
    gdn_decode.check_health()
    record_property("requested_backend", backend)
    record_property("compile_identity", identity)
    record_property("native_calls", json.dumps(counts, sort_keys=True))
