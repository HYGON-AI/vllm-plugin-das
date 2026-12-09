# SPDX-License-Identifier: Apache-2.0
"""Reuse expert weights within each group of at most sixteen token rows.

The plan belongs to the current invocation. Duplicate expert slots within a
token and invalid expert IDs retain the original per-route implementation.
"""

import torch
import triton
import triton.language as tl

from hcu_vllm_das.qwen4.low_latency_fp8_moe import _expert_mmac
from .low_latency_fp8_joint_moe import _joint as _joint_batch


@triton.jit
def _plan(IDS, MODE, DEST, M: tl.constexpr):
    route = tl.program_id(0)
    base = (route // 128) * 128
    selected = tl.load(IDS + route).to(tl.int32)
    routes = base + tl.arange(0, 128)
    ids = tl.load(IDS + routes, routes < M * 8, other=-2).to(tl.int32)
    match = (ids == selected) & (routes < M * 8)
    owner = tl.min(tl.where(match, routes, M * 8), 0)
    count = tl.sum(match.to(tl.int32), 0)
    rows = tl.arange(0, 16)
    per_row = tl.reshape(match, (16, 8))
    duplicate = tl.max(tl.sum(per_row.to(tl.int32), 1), 0) > 1
    dest = tl.min(tl.reshape(tl.where(match, routes, M * 8), (16, 8)), 1)
    grouped = (selected >= 0) & (selected < 256) & (count > 1) & ~duplicate
    tl.store(MODE + route, tl.where(grouped, tl.where(owner == route, 1, 2), 0))
    tl.store(DEST + route * 16 + rows, dest)


def make_plan(ids):
    m = ids.shape[0]
    mode = torch.empty((m * 8,), device=ids.device, dtype=torch.int32)
    dest = torch.empty((m * 8, 16), device=ids.device, dtype=torch.int32)
    _plan[(m * 8,)](ids, mode, dest, m, num_warps=4)
    return mode, dest


@triton.jit
def _grouped(
    Q, W, AS, WS, IDS, P, Y, SQ, SW, SAS, SWS, SY, MODE, DEST,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    FIRST: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    route = tl.program_id(0)
    if route >= M * 8:
        _joint_batch(
            Q, W, AS, WS, IDS, P, Y, SQ, SW, SAS, SWS, SY,
            M, N, K, FIRST, BN, BK,
        )
    else:
        mode = tl.load(MODE + route)
        if mode == 0:
            _expert_mmac(Q, W, AS, WS, IDS, P, Y, N, K, FIRST, BN, BK)
        elif mode == 1:
            expert = tl.load(IDS + route).to(tl.int64)
            lane = tl.arange(0, 16)
            dest = tl.load(DEST + route * 16 + lane)
            active = dest < M * 8
            source = (route // 128) * 16 + lane if FIRST else dest
            cols = tl.program_id(1) * BN + tl.arange(0, BN)
            inner = tl.arange(0, BK)
            acc = tl.zeros((16, BN), tl.float32)
            for start in range(tl.cdiv(K, BK)):
                k = start * BK + inner
                q = tl.load(
                    Q + source[:, None] * K + k[None, :],
                    active[:, None] & (k[None, :] < K), other=0.0,
                )
                w = tl.load(
                    W + expert * (N * K) + cols[None, :] * K + k[:, None],
                    (cols[None, :] < N) & (k[:, None] < K), other=0.0,
                )
                acc += tl.dot(q, w)
            scale = tl.load(AS + source, active, other=0.0)
            ws = tl.load(WS + expert * N + cols, cols < N, other=0.0)
            value = (acc * scale[:, None]) * ws[None, :]
            if not FIRST:
                value *= tl.load(P + dest, active, other=0.0)[:, None]
            tl.store(
                Y + dest[:, None] * N + cols[None, :], value,
                active[:, None] & (cols[None, :] < N),
            )
