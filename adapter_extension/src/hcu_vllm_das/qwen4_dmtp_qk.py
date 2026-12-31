# SPDX-License-Identifier: Apache-2.0
"""Decode-only Qwen4 DMTP Q/K preparation. Keep V and the E5M2 writer intact."""

import torch
from vllm.triton_utils import tl, triton


def supports_rope(rope):
    if not (
        getattr(rope, "head_size", None) == 256
        and getattr(rope, "rotary_dim", None) == 64
        and getattr(rope, "is_neox_style", False)
    ):
        return False
    return type(rope).__name__ == "RotaryEmbedding" or (
        type(rope).__name__ == "MRotaryEmbedding"
        and rope.mrope_interleaved
        and tuple(rope.mrope_section or ()) == (11, 11, 10)
    )


@triton.jit
def _dmtp_gemma_qk_rope(
    X, WQ, WK, POS, CACHE, Q, K,
    EPS: tl.constexpr, CACHE_LEN: tl.constexpr, POS_STRIDE: tl.constexpr,
):
    # One wave per head, packed [Q:16, K:2, V:2]. Never access a V head.
    head = tl.program_id(0)
    token = tl.program_id(1)
    d = tl.arange(0, 256)
    xptr = X + token * 5120 + head * 256
    if head < 16:
        weight = WQ
    else:
        weight = WK
    x = tl.load(xptr + d).to(tl.float32)
    gamma = tl.load(weight + d).to(tl.float32) + 1.0
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 256) + EPS)
    y = (x * inv * gamma).to(tl.bfloat16).to(tl.float32)

    # NeoX pairs channels i and i+32 in the first 64 channels only.
    rot = d < 64
    peer = d ^ 32
    xp = tl.load(xptr + peer, mask=rot, other=0).to(tl.float32)
    gp = tl.load(weight + peer, mask=rot, other=0).to(tl.float32) + 1.0
    yp = (xp * inv * gp).to(tl.bfloat16).to(tl.float32)
    lane = d % 32
    if POS_STRIDE:
        # Interleaving [11, 11, 10] fills 32 lanes with T,H,W,...,T,H.
        pos = tl.load(POS + token + (lane % 3) * POS_STRIDE)
    else:
        pos = tl.load(POS + token)
    pos = tl.where(pos < 0, pos + CACHE_LEN, pos)
    valid = rot & (pos >= 0) & (pos < CACHE_LEN)
    base = CACHE + pos * 64 + lane
    cos = tl.load(base, mask=valid, other=1).to(tl.float32)
    sin = tl.load(base + 32, mask=valid, other=0).to(tl.float32)
    # Match the BF16 boundaries in the native Gemma norm and rotate_half.
    a = (y * cos).to(tl.bfloat16).to(tl.float32)
    b = (yp * sin).to(tl.bfloat16).to(tl.float32)
    out = tl.where(rot, tl.where(d < 32, a - b, a + b), y)
    if head < 16:
        tl.store(Q + token * 4096 + head * 256 + d, out)
    else:
        tl.store(K + token * 512 + (head - 16) * 256 + d, out)


def fused_qk_rope(layer, qkv, positions):
    """Return None for other layouts so the caller uses the original modules."""
    n = qkv.shape[0]
    wq, wk = layer.q_norm.weight, layer.k_norm.weight
    eps = layer.q_norm.variance_epsilon
    if not (
        qkv.is_cuda and 0 < n <= 256 and n % 4 == 0
        and qkv.shape == (n, 5120) and qkv.is_contiguous()
        and wq.shape == wk.shape == (256,)
        and wq.is_contiguous() and wk.is_contiguous()
        and qkv.dtype == wq.dtype == wk.dtype == torch.bfloat16
        and qkv.device == wq.device == wk.device == positions.device
        and eps == layer.k_norm.variance_epsilon
        and positions.dtype in (torch.int32, torch.int64)
        and positions.shape in ((n,), (3, n))
        and positions.stride(-1) == 1
    ):
        return None
    if positions.ndim == 2 and type(layer.rotary_emb).__name__ != "MRotaryEmbedding":
        return None
    cache = layer.rotary_emb._match_cos_sin_cache_dtype(qkv)
    if not (
        cache.device == qkv.device and cache.dtype == qkv.dtype
        and cache.ndim == 2 and cache.shape[1] == 64 and cache.is_contiguous()
    ):
        return None
    q = qkv.new_empty((n, 4096))
    k = qkv.new_empty((n, 512))
    stride = positions.stride(0) if positions.ndim == 2 else 0
    _dmtp_gemma_qk_rope[(18, n)](
        qkv, wq, wk, positions, cache, q, k, eps, cache.shape[0], stride,
        num_warps=1,
    )
    return q, k
