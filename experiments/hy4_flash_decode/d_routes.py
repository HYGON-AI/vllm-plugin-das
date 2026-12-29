# SPDX-License-Identifier: Apache-2.0
"""Short HY4 TP4 decode rows. One extra CTA checks the complete ID tensor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _routes(X, W, Ids, Y, Masked, Out, Active, Ok, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    if row == N:
        i = tl.arange(0, B)
        ids_all = tl.load(Ids + i, i < N * 16, other=-1)
        bad = (ids_all < -1) | (ids_all >= 512)
        tl.store(Ok, tl.sum(bad.to(tl.int32), 0) == 0)
    else:
        slot = tl.arange(0, 16)
        offset = row * 16 + slot
        ids = tl.load(Ids + offset)
        weights = tl.load(W + offset)
        valid = (ids >= 0) & (ids < 512)
        active = tl.sum((valid & (weights != 0)).to(tl.int32), 0) != 0
        # Keep distinct filler IDs for partially masked graph rows. Avoid
        # scans on normal and fully padded rows. The ID check runs on both.
        used = tl.sum(valid.to(tl.int32), 0)
        routes = tl.where(valid, ids, slot)
        if (used > 0) & (used < 16):
            free = tl.sum((ids[:, None] == slot[None, :]).to(tl.int32), 0) == 0
            rank = tl.cumsum(free.to(tl.int32), 0)
            need = tl.cumsum((~valid).to(tl.int32), 0)
            match = (rank[None, :] == need[:, None]) & free[None, :]
            dummy = tl.sum(tl.where(match, slot[None, :], 0), 1)
            routes = tl.where(valid, ids, dummy)
        tl.store(Out + offset, routes)
        tl.store(Masked + offset, tl.where(valid, weights, 0.0))
        tl.store(Active + row, active)
        col = tl.arange(0, 2048)
        values = tl.load(X + row * 1536 + col, col < 1536, other=0)
        tl.store(Y + row * 1536 + col, tl.where(active, values, 0), col < 1536)


def supported(x, w, ids, experts):
    return (
        experts == 512
        and x.ndim == 2
        and 0 < x.shape[0] <= 128
        and x.shape[1] == 1536
        and ids.shape == w.shape == (x.shape[0], 16)
        and (x.dtype, w.dtype, ids.dtype)
        == (torch.bfloat16, torch.float32, torch.int32)
        and all(t.is_contiguous() and t.device == x.device for t in (x, w, ids))
    )


def launch(x, w, ids):
    n = x.shape[0]
    y, m, r = map(torch.empty_like, (x, w, ids))
    active = torch.empty((n, 1), device=x.device, dtype=torch.bool)
    ok = torch.empty((), device=x.device, dtype=torch.bool)
    _routes[(n + 1,)](
        x, w, ids, y, m, r, active, ok, n, triton.next_power_of_2(n * 16), num_warps=2
    )
    return (y, m, r, active), ok


def checked(x, w, ids):
    tensors, ok = launch(x, w, ids)
    torch._assert_async(ok, "AITER W4A8 expert ID out of range")
    return tensors
