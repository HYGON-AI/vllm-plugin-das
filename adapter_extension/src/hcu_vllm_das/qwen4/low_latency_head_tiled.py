# SPDX-License-Identifier: Apache-2.0
"""BF16 vocabulary projection with a tile selected for the actual row count."""
from collections import Counter
import torch
from vllm.triton_utils import triton, tl

_calls = Counter()


@triton.jit
def _head_tiled(X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                SX: tl.constexpr, SW: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr):
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, K, 128):
        x = tl.load(X + m[:, None] * SX + base + k[None, :],
                    m[:, None] < M, other=0)
        w = tl.load(W + n[None, :] * SW + base + k[:, None],
                    n[None, :] < N, other=0)
        acc += tl.dot(x, w)
    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.bfloat16),
             (m[:, None] < M) & (n[None, :] < N))


def head_tiled(x, weight):
    m = x.shape[0]
    n, k = weight.shape
    if m <= 16:
        bm, bn, warps = 16, 64, 2
    elif m <= 32:
        bm, bn, warps = 32, 128, 4
    elif m <= 64:
        bm, bn, warps = 64, 128, 8
    else:
        bm, bn, warps = 128, 128, 8
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _head_tiled[(triton.cdiv(n, bn), triton.cdiv(m, bm))](
        x, weight, out, m, n, k, x.stride(0), weight.stride(0), bm, bn,
        num_warps=warps, num_stages=1,
    )
    _calls[str(m)] += 1
    return out
