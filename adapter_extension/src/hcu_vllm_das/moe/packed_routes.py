# SPDX-License-Identifier: Apache-2.0
"""Prepare packed AITER W4A8 routes on device, including Graph padding."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, W, I, Y, V, J, Active, Good, K: tl.constexpr,
          H: tl.constexpr, E: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    ptr = row * K + k
    ids = tl.load(I + ptr)
    weights = tl.load(W + ptr)
    legal = (ids >= -1) & (ids < E)
    valid = legal & (ids >= 0)
    weights = tl.where(valid, weights, 0.)
    active = tl.max(((weights != 0.) | (weights != weights)).to(tl.int32), 0)
    tl.store(Good + row, tl.min(legal.to(tl.int32), 0))
    tl.store(Active + row, active)
    # Fill each padding slot with the corresponding unused expert in 0..K-1.
    # AITER sorts through a single cell per (token, expert), even at weight 0.
    free = tl.max((ids[:, None] == k[None, :]).to(tl.int32), 0) == 0
    lower = k[:, None] >= k[None, :]
    rank = tl.sum((lower & free[None, :]).to(tl.int32), 1)
    holes = tl.sum((lower & (~valid)[None, :]).to(tl.int32), 1)
    match = (holes[:, None] == rank[None, :]) & free[None, :]
    dummy = tl.sum(tl.where(match, k[None, :], 0), 1)
    tl.store(J + ptr, tl.where(valid, ids, dummy))
    tl.store(V + ptr, weights)
    offset = tl.arange(0, 2048)
    col = row * H + offset
    values = tl.load(X + col, mask=offset < H, other=0.)
    tl.store(Y + col, tl.where(active != 0, values, 0.), mask=offset < H)


def prepare_routes(x, weights, ids, *, experts):
    """Call only for the model-qualified, contiguous BF16/FP32 route layouts."""
    if (experts, x.shape[1], ids.shape[1]) not in ((256, 2048, 8), (512, 1536, 16)):
        raise ValueError("Unsupported W4A8 route geometry")
    n = x.shape[0]
    y = torch.empty_like(x)
    v = torch.empty_like(weights)
    j = torch.empty_like(ids, dtype=torch.int32)
    active = torch.empty((n, 1), dtype=torch.bool, device=x.device)
    good = torch.empty_like(active)
    _pack[(n,)](x, weights, ids, y, v, j, active, good,
                K=ids.shape[1], H=x.shape[1], E=experts, num_warps=1)
    torch._assert_async(good.all(), "AITER W4A8 expert ID out of range")
    return y, v, j, active
