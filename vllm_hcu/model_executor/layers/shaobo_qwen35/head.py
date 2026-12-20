# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense BF16 logits for the exact 248320 x 5120 TP1 output layer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _small_head_gemm(
    x,
    w,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK):
        kk = i * BK + inner
        a = tl.load(x + rows[:, None] * K + kk[None, :], rows[:, None] < M, 0.0)
        b = tl.load(w + cols[:, None] * K + kk[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        out + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), rows[:, None] < M
    )


def run(x, w, tile):
    m, k = x.shape
    n = w.shape[0]
    tm, tn, tk, warps, stages = tile
    assert (n, k) == (248320, 5120) and n % tn == 0 and k % tk == 0
    assert w.shape[1] == k and x.is_contiguous() and w.is_contiguous()
    y = x.new_empty((m, n))
    _small_head_gemm[(n // tn, triton.cdiv(m, tm))](
        x, w, y, m, n, k, tm, tn, tk, num_warps=warps, num_stages=stages
    )
    return y


@triton.jit
def _partial_argmax(
    x, vals, ids, n: tl.constexpr, tiles: tl.constexpr, block: tl.constexpr
):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    v = tl.load(x + row * n + cols, cols < n, float("-inf")).to(tl.float32)
    # Torch selects the first NaN ahead of all ordinary values, including +inf.
    nan_index = tl.min(tl.where(v != v, cols, 2147483647), 0)  # noqa: PLR0124 - Triton NaN check
    maximum = tl.max(tl.where(v == v, v, float("-inf")), 0)  # noqa: PLR0124 - Triton NaN check
    idx = tl.min(tl.where(v == maximum, cols, 2147483647), 0)
    tl.store(
        vals + row * tiles + tile,
        tl.where(nan_index < 2147483647, float("nan"), maximum),
    )
    tl.store(ids + row * tiles + tile, tl.where(nan_index < 2147483647, nan_index, idx))


@triton.jit
def _combine_argmax(vals, ids, y, tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    v = tl.load(vals + row * tiles + cols, cols < tiles, float("-inf"))
    idx = tl.load(ids + row * tiles + cols, cols < tiles, 2147483647)
    nan_index = tl.min(tl.where(v != v, idx, 2147483647), 0)  # noqa: PLR0124 - Triton NaN check
    maximum = tl.max(tl.where(v == v, v, float("-inf")), 0)  # noqa: PLR0124 - Triton NaN check
    max_index = tl.min(tl.where(v == maximum, idx, 2147483647), 0)
    tl.store(
        y + row, tl.where(nan_index < 2147483647, nan_index, max_index).to(tl.int64)
    )


def argmax(x, block, warps):
    m, n = x.shape
    tiles = triton.cdiv(n, block)
    v = torch.empty((m, tiles), device=x.device, dtype=torch.float32)
    ids = torch.empty_like(v, dtype=torch.int32)
    result = torch.empty(m, device=x.device, dtype=torch.int64)
    _partial_argmax[(m, tiles)](x, v, ids, n, tiles, block, num_warps=warps)
    _combine_argmax[(m,)](
        v, ids, result, tiles, triton.next_power_of_2(tiles), num_warps=4
    )
    return result
