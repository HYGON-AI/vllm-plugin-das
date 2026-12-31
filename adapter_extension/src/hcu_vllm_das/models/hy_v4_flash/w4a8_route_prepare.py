# SPDX-License-Identifier: Apache-2.0
"""Fuse Flash's native W4A8 input masking and unique padding routes."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["rows"])
def _prepare_routes(
    X, W, IDS, VALUES, WEIGHTS, ROUTES, ACTIVE, OK, rows,
    EXPERTS: tl.constexpr, CHECK: tl.constexpr,
    X_ROW: tl.constexpr, X_COL: tl.constexpr,
    W_ROW: tl.constexpr, W_COL: tl.constexpr,
    ID_ROW: tl.constexpr, ID_COL: tl.constexpr,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= rows:
        # Validate the original IDs, including inactive zero-weight routes.
        # Each validation program owns one flag. No host read or atomic reset.
        pos = (row - rows) * CHECK + tl.arange(0, CHECK)
        raw = tl.load(IDS + pos // 16 * ID_ROW + pos % 16 * ID_COL,
                      mask=pos < rows * 16, other=-1)
        bad = (raw < -1) | (raw >= EXPERTS)
        tl.store(OK + (row - rows), tl.sum(bad.to(tl.int32), 0) == 0)
        return
    slot = tl.arange(0, 16)
    ids = tl.load(IDS + row * ID_ROW + slot * ID_COL)
    weights = tl.load(W + row * W_ROW + slot * W_COL)
    valid = (ids >= 0) & (ids < EXPERTS)
    active = tl.sum((valid & (weights != 0)).to(tl.int32), 0) != 0

    # Only a partially active row needs to find holes in the ID set.
    count = tl.sum(valid.to(tl.int32), 0)
    routes = tl.where(valid, ids, slot).to(tl.int32)
    if (count > 0) & (count < 16):
        free = tl.sum((ids[:, None] == slot[None, :]).to(tl.int32), 0) == 0
        free_rank = tl.cumsum(free.to(tl.int32), 0)
        pad_rank = tl.cumsum((~valid).to(tl.int32), 0)
        match = (free_rank[None, :] == pad_rank[:, None]) & free[None, :]
        dummy = tl.sum(tl.where(match, slot[None, :], 0), 1)
        routes = tl.where(valid, routes, dummy).to(tl.int32)
    tl.store(ROUTES + row * 16 + slot, routes)
    tl.store(WEIGHTS + row * 16 + slot, tl.where(valid, weights, 0))
    tl.store(ACTIVE + row, active)

    cols = tl.arange(0, BLOCK)
    values = tl.load(X + row * X_ROW + cols * X_COL, cols < HIDDEN, other=0)
    tl.store(VALUES + row * HIDDEN + cols, tl.where(active, values, 0), cols < HIDDEN)


def _launch(x, weights, ids, experts):
    rows, hidden = x.shape
    values = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    masked_weights = torch.empty(weights.shape, dtype=weights.dtype, device=x.device)
    routes = torch.empty(ids.shape, dtype=torch.int32, device=x.device)
    active = torch.empty((rows, 1), dtype=torch.bool, device=x.device)
    block = triton.next_power_of_2(hidden)
    checks = triton.cdiv(rows * 16, block)
    flags = torch.empty(checks, dtype=torch.bool, device=x.device)
    _prepare_routes[(rows + checks,)](
        x, weights, ids, values, masked_weights, routes, active, flags, rows,
        experts, block, *x.stride(), *weights.stride(), *ids.stride(),
        hidden, block, num_warps=4,
    )
    ok = flags.view(()) if checks == 1 else flags.all()
    return (values, masked_weights, routes, active), ok


def prepare_native_w4a8_routes(x, weights, ids, experts):
    """Mask inputs and check all original routes before the native sorter."""
    result, ok = _launch(x, weights, ids, experts)
    torch._assert_async(ok, 'AITER W4A8 expert ID out of range')
    return result
