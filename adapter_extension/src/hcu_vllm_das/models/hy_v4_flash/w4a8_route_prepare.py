# SPDX-License-Identifier: Apache-2.0
"""Fuse Flash's native W4A8 input masking and unique padding routes."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _prepare_routes(
    X, W, IDS, VALUES, WEIGHTS, ROUTES, ACTIVE,
    X_ROW: tl.constexpr, X_COL: tl.constexpr,
    W_ROW: tl.constexpr, W_COL: tl.constexpr,
    ID_ROW: tl.constexpr, ID_COL: tl.constexpr,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.arange(0, 16)
    ids = tl.load(IDS + row * ID_ROW + slot * ID_COL)
    weights = tl.load(W + row * W_ROW + slot * W_COL)
    valid = ids >= 0
    active = tl.sum((valid & (weights != 0)).to(tl.int32), 0) != 0

    # Each padding slot needs a distinct ID absent from the valid routes.
    # Sixteen candidate IDs suffice for sixteen routes, including full padding.
    blocked = tl.sum((ids[:, None] == slot[None, :]).to(tl.int32), 0) != 0
    free = ~blocked
    free_rank = tl.cumsum(free.to(tl.int32), 0) - 1
    pad_rank = tl.cumsum((~valid).to(tl.int32), 0) - 1
    match = (free_rank[None, :] == pad_rank[:, None]) & free[None, :]
    dummy = tl.sum(tl.where(match, slot[None, :], 0), 1)
    tl.store(ROUTES + row * 16 + slot, tl.where(valid, ids, dummy).to(tl.int32))
    tl.store(WEIGHTS + row * 16 + slot, tl.where(valid, weights, 0))
    tl.store(ACTIVE + row, active)

    cols = tl.arange(0, BLOCK)
    values = tl.load(X + row * X_ROW + cols * X_COL, cols < HIDDEN, other=0)
    tl.store(VALUES + row * HIDDEN + cols, tl.where(active, values, 0), cols < HIDDEN)


def prepare_native_w4a8_routes(x, weights, ids):
    """Prepare the admitted BF16 H=1536, topk=16 resident-GPU path.

    Shape, dtype, device and expert-ID validation belongs to the caller.
    Routing arithmetic and the native sorter's unique-ID contract are unchanged.
    """
    rows, hidden = x.shape
    values = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    masked_weights = torch.empty(weights.shape, dtype=weights.dtype, device=x.device)
    routes = torch.empty(ids.shape, dtype=torch.int32, device=x.device)
    active = torch.empty((rows, 1), dtype=torch.bool, device=x.device)
    _prepare_routes[(rows,)](
        x, weights, ids, values, masked_weights, routes, active,
        *x.stride(), *weights.stride(), *ids.stride(),
        hidden, triton.next_power_of_2(hidden), num_warps=4,
    )
    return values, masked_weights, routes, active
