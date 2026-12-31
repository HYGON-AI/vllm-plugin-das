# SPDX-License-Identifier: Apache-2.0
"""Prepare native1536 decode inputs on the stream that issues DeepEP dispatch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_dispatch(X, W, IDs, Values, Weights, Checks):
    # Batch size only determines the grid. One program owns a whole token.
    row = tl.program_id(0)
    slots = row * 16 + tl.arange(0, 16)
    ids = tl.load(IDs + slots)
    valid = ids >= 0
    live = tl.max(valid.to(tl.int32), 0) != 0
    bad_id = (ids < -1) | (ids >= 512)

    # Integer views preserve signed zero and subnormal values bit-for-bit.
    # Check exponent bits *after* masking, so padding can contain NaN/Inf.
    w = tl.where(valid, tl.load(W + slots), 0)
    tl.store(Weights + slots, w)
    columns = tl.arange(0, 2048)
    offsets = row * 1536 + columns
    x = tl.load(X + offsets, columns < 1536, 0)
    x = tl.where(live, x, 0)
    tl.store(Values + offsets, x, columns < 1536)
    nonfinite_x = (x & 0x7F80) == 0x7F80
    nonfinite_w = (w & 0x7F800000) == 0x7F800000

    # The common valid path has no atomics. Multiple invalid rows may fail
    # the same check. Only clear flags, never overwrite another row's failure.
    if tl.max(bad_id.to(tl.int32), 0) != 0:
        tl.atomic_xchg(Checks, 0, sem="relaxed")
    if (tl.max(nonfinite_x.to(tl.int32), 0) | tl.max(nonfinite_w.to(tl.int32), 0)) != 0:
        tl.atomic_xchg(Checks + 1, 0, sem="relaxed")


def prepare_dispatch_inputs(x, weights, ids):
    """Called only after the native LL shape, type and layout checks."""
    values = torch.empty_like(x)
    masked_weights = torch.empty_like(weights)
    checks = torch.ones(2, dtype=torch.int32, device=x.device)
    _prepare_dispatch[(x.shape[0],)](
        x.view(torch.int16), weights.view(torch.int32), ids,
        values.view(torch.int16), masked_weights.view(torch.int32), checks,
        num_warps=4,
    )
    torch._assert_async(checks[0], 'Flash expert ID out of range')
    torch._assert_async(checks[1], 'Flash LL input or router weights are nonfinite')
    return values, masked_weights
