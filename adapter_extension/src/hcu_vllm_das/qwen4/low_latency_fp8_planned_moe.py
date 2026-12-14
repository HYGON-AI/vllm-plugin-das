"""Opt-in M2/M3/M4 expert reuse with once-per-call grouping metadata."""
import os
from collections import Counter
_selected_m = Counter()
import torch
import triton
import triton.language as tl
from .low_latency_fp8_moe import _expert_mmac
from .low_latency_fp8_joint_moe import _joint


@triton.jit
def _make_plan(IDS, MODE, DEST, M: tl.constexpr):
    route = tl.program_id(0)
    selected = tl.load(IDS + route).to(tl.int32)
    routes = tl.arange(0, 32)
    ids = tl.load(IDS + routes, routes < M * 8, other=-2).to(tl.int32)
    match = (ids == selected) & (routes < M * 8)
    owner = tl.min(tl.where(match, routes, 32), 0)
    count = tl.sum(match.to(tl.int32), 0)
    rows = tl.arange(0, 4)
    per_row = match[None, :] & (routes[None, :] // 8 == rows[:, None])
    row_counts = tl.sum(per_row.to(tl.int32), 1)
    duplicate = tl.max(row_counts, 0) > 1
    dest = tl.min(tl.where(per_row, routes[None, :], 32), 1)
    grouped = (selected >= 0) & (selected < 256) & (count > 1) & ~duplicate
    mode = tl.where(grouped, tl.where(owner == route, 1, 2), 0)
    tl.store(MODE + route, mode)
    tl.store(DEST + route * 4 + rows, dest)


def make_plan(ids):
    m = ids.shape[0]
    assert m in (2, 3, 4)
    _selected_m[str(m)] += 1
    mode = torch.empty((m * 8,), dtype=torch.int32, device=ids.device)
    dest = torch.empty((m * 8, 4), dtype=torch.int32, device=ids.device)
    _make_plan[(m * 8,)](ids, mode, dest, m, num_warps=4)
    return mode, dest


@triton.jit
def _planned_expert(Q, W, AS, WS, IDS, P, Y, MODE, DEST,
                    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    FIRST: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CACHE: tl.constexpr = ""):
    route = tl.program_id(0)
    mode = tl.load(MODE + route)
    if mode == 0:
        _expert_mmac(Q, W, AS, WS, IDS, P, Y, N, K, FIRST, BN, BK, CACHE)
    elif mode == 1:
        expert = tl.load(IDS + route).to(tl.int64)
        lane = tl.arange(0, 16)
        dest = tl.load(DEST + route * 4 + lane, lane < 4, other=32)
        active = (lane < M) & (dest < M * 8)
        source = lane if FIRST else dest
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        acc = tl.zeros((16, BN), tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + inner
            q = tl.load(Q + source[:, None] * K + k[None, :],
                        active[:, None] & (k[None, :] < K), other=0.0)
            w = tl.load(W + expert * (N * K) + cols[None, :] * K + k[:, None],
                        (cols[None, :] < N) & (k[:, None] < K), other=0.0,
                        cache_modifier=CACHE)
            acc += tl.dot(q, w)
        scale = tl.load(AS + source, active, other=0.0)
        ws = tl.load(WS + expert * N + cols, cols < N, other=0.0)
        value = (acc * scale[:, None]) * ws[None, :]
        if not FIRST:
            probability = tl.load(P + dest, active, other=0.0)
            value *= probability[:, None]
        tl.store(Y + dest[:, None] * N + cols[None, :], value,
                 active[:, None] & (cols[None, :] < N))


@triton.jit
def _planned_joint(Q, W, AS, WS, IDS, P, Y, SQ, SW, SAS, SWS, SY,
                   MODE, DEST, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   FIRST: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CACHE: tl.constexpr = ""):
    if tl.program_id(0) < M * 8:
        _planned_expert(Q, W, AS, WS, IDS, P, Y, MODE, DEST,
                        M, N, K, FIRST, BN, BK, CACHE)
    else:
        _joint(Q, W, AS, WS, IDS, P, Y, SQ, SW, SAS, SWS, SY,
               M, N, K, FIRST, BN, BK, CACHE)



def audit():
    return {'enabled': os.getenv('HCU_QWEN4_FP8_PLANNED_MOE', '0') == '1',
            'selected_m': dict(_selected_m), 'supported_rows': [2, 3, 4],
            'counts_scope': 'Eager/capture calls; graph replay does not update Python counters',
            'request_tensor_cache': False, 'plan_per_call': True,
            'duplicate_slots': 'Native per-route fallback', 'num_warps': 2,
            'planned_stage1_requested': os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1',
            'first_bn_bk': [64, 256],
            'm2_first_bn_bk': [32 if os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1' else 64, 256],
            'second_bn_bk': [32 if os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1' else 64, 128],
            'num_stages': 1 if os.getenv('HCU_QWEN4_FP8_PLANNED_STAGE1', '0') == '1' else 2}
