# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit tests for Qwen4Exp PCP GDN prefix-scan associative recurrence."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hcu_vllm_das import environment, qwen4_gdn_prefix_scan, qwen4_pcp_config


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_gdn_prefix_scan_env_policy(monkeypatch):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"]
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=4),
        additional_config={},
    )
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    assert environment.qwen4_pcp_gdn_prefix_scan_enabled() is False
    assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == "head"
    assert qwen4_pcp_config.qwen4_gdn_head_size(cfg) == 4

    monkeypatch.setenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", "1")
    assert environment.qwen4_pcp_gdn_prefix_scan_enabled() is True
    assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == "prefix_scan"
    assert qwen4_pcp_config.qwen4_gdn_head_size(cfg) == 1

    # Master kill switch disables prefix scan.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert environment.qwen4_pcp_gdn_prefix_scan_enabled() is False
    assert qwen4_pcp_config.qwen4_gdn_mode(cfg) == "head"


def test_compose_associativity_and_state_propagation():
    torch.manual_seed(7)
    k, v = 8, 12
    # Three random affine operators [A; B] of shape (k+v, k).
    ops = [torch.randn(3, k + v, k) * 0.3 for _ in range(3)]
    for op in ops:
        op[:, :k, :] += torch.eye(k) * 0.5

    lhs = qwen4_gdn_prefix_scan.compose(
        qwen4_gdn_prefix_scan.compose(ops[0], ops[1]), ops[2]
    )
    rhs = qwen4_gdn_prefix_scan.compose(
        ops[0], qwen4_gdn_prefix_scan.compose(ops[1], ops[2])
    )
    assert torch.allclose(lhs, rhs, atol=1e-5)

    # Check S -> S @ A + B matches sequential application.
    state = torch.randn(3, v, k)
    seq = state.clone()
    for op in ops:
        seq = seq @ op[:, :k, :] + op[:, k:, :]
    direct = state @ lhs[:, :k, :] + lhs[:, k:, :]
    assert torch.allclose(direct, seq, atol=1e-5)


def _scan_worker(rank: int, world: int, port: int, seed: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        gen = torch.Generator().manual_seed(seed)
        k, v = 6, 8
        # 2*world virtual chunks in causal order.
        all_ops = torch.randn((2 * world, 2, k + v, k), generator=gen) * 0.25
        all_ops[:, :, :k, :] += torch.eye(k) * 0.6

        chunks = (rank, 2 * world - 1 - rank)
        local = torch.stack([all_ops[c] for c in chunks], dim=0)
        group = SimpleNamespace(
            rank_in_group=rank,
            world_size=world,
            ranks=list(range(world)),
            device_group=dist.group.WORLD,
        )
        prefixes = qwen4_gdn_prefix_scan.exclusive_scan(local, group)

        # Compute exact sequential exclusive prefix on all_ops.
        identity = torch.zeros((2, k + v, k))
        identity[:, :k, :] = torch.eye(k)
        expected = [identity]
        running = identity
        for c in range(2 * world - 1):
            running = qwen4_gdn_prefix_scan.compose(running, all_ops[c])
            expected.append(running)

        for slot, chunk in enumerate(chunks):
            assert torch.allclose(prefixes[slot], expected[chunk], atol=1e-4), (
                f"rank={rank} slot={slot} chunk={chunk} max_diff="
                f"{(prefixes[slot] - expected[chunk]).abs().max().item()}"
            )
        out_queue.put((rank, True))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_exclusive_scan_matches_sequential_gloo(world_size: int):
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_scan_worker, args=(world_size, port, 123 + world_size, q), nprocs=world_size, join=True)
    results = [q.get() for _ in range(world_size)]
    assert sorted(results) == [(r, True) for r in range(world_size)]


@pytest.mark.skipif(
    os.environ.get("VLLM033_HCU_TEST") != "1" or not torch.cuda.is_available(),
    reason="Requires HCU GPU with VLLM033_HCU_TEST=1",
)
def test_scan_triton_kernels_match_reference_hcu():
    from hcu_vllm_das.qwen4_gdn_scan_kernels import affine_summary, causal_conv

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    t, c, w = 130, 64, 3
    raw = torch.randn((t, c), device=device, dtype=torch.bfloat16)
    history = torch.randn((c, w), device=device, dtype=torch.bfloat16)
    weights = torch.randn((c, w + 1), device=device, dtype=torch.bfloat16)
    bias = torch.randn((c,), device=device, dtype=torch.bfloat16)

    out = causal_conv(raw, history, weights, bias, activation="silu")
    # PyTorch FP32 reference.
    seq = torch.cat((history.T, raw), dim=0).float()  # (w+t, c)
    ref = torch.zeros((t, c), device=device, dtype=torch.float32)
    for tap in range(w + 1):
        ref += seq[tap : tap + t] * weights[:, tap].float()
    ref += bias.float()
    ref = torch.nn.functional.silu(ref).to(raw.dtype)
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # Check affine_summary matches sequential chunk state update.
    k_dim, v_dim, heads = 64, 64, 4
    tokens = 128
    k_t = torch.randn((1, tokens, heads, k_dim), device=device, dtype=torch.bfloat16) * 0.2
    w_t = torch.randn((1, tokens, heads, k_dim), device=device, dtype=torch.bfloat16) * 0.2
    u_t = torch.randn((1, tokens, heads, v_dim), device=device, dtype=torch.bfloat16) * 0.2
    g_t = -torch.rand((1, tokens, heads), device=device, dtype=torch.float32) * 0.5

    summary = affine_summary(k_t, w_t, u_t, g_t)  # (heads, k+v, k)
    s0 = torch.randn((heads, v_dim, k_dim), device=device, dtype=torch.float32) * 0.2
    # Sequential chunk recurrence (chunk size 64).
    s = s0.clone()
    for start in range(0, tokens, 64):
        end = min(start + 64, tokens)
        kc = k_t[0, start:end].float()
        wc = w_t[0, start:end].float()
        uc = u_t[0, start:end].float()
        gc = g_t[0, start:end].float()
        g_last = gc[-1]  # (heads,)
        # v_new = u - w @ S^T
        v_new = uc - torch.einsum("thk,hvk->thv", wc, s)
        decay_k = torch.exp((g_last[None, :] - gc))[:, :, None] * kc
        s = s * torch.exp(g_last)[:, None, None] + torch.einsum("thv,thk->hvk", v_new, decay_k)
    direct = s0 @ summary[:, :k_dim, :] + summary[:, k_dim:, :]
    assert torch.allclose(direct, s, atol=2e-2, rtol=2e-2)
