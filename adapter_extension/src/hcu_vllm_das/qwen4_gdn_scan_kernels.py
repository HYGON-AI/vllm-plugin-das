# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Local causal convolution and final-only FP32 WY affine summaries."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _conv(
    X,
    History,
    Weight,
    Bias,
    Y,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tok, channel = idx // C, idx % C
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in range(W):
        pos = tok + tap - (W - 1)
        raw = tl.load(
            X + pos * C + channel, (idx < N * C) & (pos >= 0), other=0
        ).to(tl.float32)
        old = tl.load(
            History + channel * (W - 1) + pos + W - 1,
            (idx < N * C) & (pos < 0),
            other=0,
        ).to(tl.float32)
        weight = tl.load(Weight + channel * W + tap, channel < C, other=0).to(
            tl.float32
        )
        acc += tl.where(pos >= 0, raw, old) * weight
    if HAS_BIAS:
        acc += tl.load(Bias + channel, channel < C, other=0).to(tl.float32)
    if SILU:
        acc *= tl.sigmoid(acc)
    tl.store(Y + idx, acc, idx < N * C)


def causal_conv(raw, history, weight, bias, activation):
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported GDN convolution activation: {activation}")
    weight, history = weight.contiguous(), history.contiguous()
    n, c = raw.shape
    out = torch.empty_like(raw)
    _conv[(triton.cdiv(n * c, 256),)](
        raw.contiguous(),
        history,
        weight,
        bias,
        out,
        n,
        c,
        weight.shape[-1],
        bias is not None,
        activation is not None,
        256,
    )
    return out


@triton.jit
def _summary(
    Kptr,
    Wptr,
    Uptr,
    Gptr,
    Initial,
    Final,
    T: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BK)
    head = tl.program_id(1)
    grouped = head // (H // HK)
    base = (head * (K + V) + row[:, None]) * K + col[None, :]
    state = tl.load(
        Initial + base, (row[:, None] < K + V) & (col[None, :] < K), other=0
    )
    for start in range(tl.cdiv(T, BT)):
        tok = start * BT + tl.arange(0, BT)
        valid = tok < T
        w = tl.load(
            Wptr + (tok[:, None] * H + head) * K + col[None, :],
            valid[:, None] & (col[None, :] < K),
            other=0,
        ).to(tl.float32)
        k = tl.load(
            Kptr + (tok[:, None] * HK + grouped) * K + col[None, :],
            valid[:, None] & (col[None, :] < K),
            other=0,
        ).to(tl.float32)
        u = tl.load(
            Uptr + (tok[:, None] * H + head) * V + row[None, :] - K,
            valid[:, None] & (row[None, :] >= K) & (row[None, :] < K + V),
            other=0,
        ).to(tl.float32)
        g = tl.load(Gptr + tok * H + head, valid, other=0).to(tl.float32)
        last = tl.minimum((start + 1) * BT, T) - 1
        gl = tl.load(Gptr + last * H + head).to(tl.float32)
        residual = u - tl.dot(w, tl.trans(state), input_precision="ieee")
        residual *= tl.where(valid, tl.exp(gl - g), 0)[:, None]
        state = state * tl.exp(gl) + tl.dot(
            tl.trans(residual), k, input_precision="ieee"
        )
    tl.store(Final + base, state, (row[:, None] < K + V) & (col[None, :] < K))


def affine_summary(k, w, u, g):
    """Return [A; B], with S_out = S_in @ A + B and S in [H,V,K]."""
    _, t, hk, dim = k.shape
    heads, value = u.shape[-2:]
    initial = torch.zeros(
        (heads, dim + value, dim), device=k.device, dtype=torch.float32
    )
    initial[:, :dim] = torch.eye(dim, device=k.device, dtype=torch.float32)
    final = torch.empty_like(initial)
    _summary[(triton.cdiv(dim + value, 32), heads)](
        k.contiguous(),
        w.contiguous(),
        u.contiguous(),
        g.contiguous(),
        initial,
        final,
        t,
        heads,
        hk,
        dim,
        value,
        64,
        max(16, triton.next_power_of_2(dim)),
        32,
        num_warps=4,
        num_stages=1,
    )
    return final
