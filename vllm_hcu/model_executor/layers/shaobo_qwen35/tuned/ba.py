# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import torch
import triton
import triton.language as tl


@triton.jit
def q27_ba(
    X,
    W,
    Part,
    Y,
    M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SP: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    s = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for z in range(5120 // (BK * SP)):
        h = (s * (5120 // SP) + z * BK) + tl.arange(0, BK)
        a = tl.load(X + i[:, None] * 5120 + h[None, :], (i < M)[:, None], 0.0)
        w = tl.load(W + j[:, None] * 5120 + h[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    dest = i[:, None] * 96 + j[None, :]
    if SP == 1:
        tl.store(Y + dest, acc, mask=(i < M)[:, None])
    else:
        tl.store(Part + (s * M * 96) + dest, acc, mask=(i < M)[:, None])


@triton.jit
def q27_ba_sum(Part, Y, M: tl.constexpr, SP: tl.constexpr):
    t = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.full((256,), 0.0, tl.float32)
    for i in tl.static_range(SP):
        a += tl.load(Part + i * M * 96 + t, t < M * 96, 0.0)
    tl.store(Y + t, a, t < M * 96)


def launch(x, w, cfg):
    m = x.size(0)
    bm, bn, bk, sp, nw, stages = cfg
    partial = (
        torch.empty((sp, m, 96), device=x.device, dtype=torch.float32)
        if sp > 1
        else None
    )
    y = torch.empty((m, 96), device=x.device, dtype=torch.bfloat16)
    q27_ba[(triton.cdiv(m, bm), 96 // bn, sp)](
        x, w, partial, y, m, bm, bn, bk, sp, num_warps=nw, num_stages=stages
    )
    if sp > 1:
        q27_ba_sum[(triton.cdiv(96 * m, 256),)](partial, y, m, sp, num_warps=1)
    return y
