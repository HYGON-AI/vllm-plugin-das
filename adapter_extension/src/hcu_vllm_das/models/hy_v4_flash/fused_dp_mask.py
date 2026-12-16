# SPDX-License-Identifier: Apache-2.0
"""Read the replay-time DP scalar once per token and mask all three buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mask_graph_inputs(Active, X, W, IDs, OutX, OutW, OutIDs):
    row = tl.program_id(0)
    live = tl.load(Active) != 0
    cols = tl.arange(0, 2048)
    offs = row * 1536 + cols
    # Integer views preserve BF16 and FP32 NaNs, subnormals and signed zero.
    value = tl.load(X + offs, (cols < 1536) & live, 0)
    tl.store(OutX + offs, value, cols < 1536)
    slots = row * 16 + tl.arange(0, 16)
    tl.store(OutW + slots, tl.where(live, tl.load(W + slots), 0))
    tl.store(OutIDs + slots, tl.where(live, tl.load(IDs + slots), -1))


def fused_dp_mask(active, x, weights, ids):
    # Only called for the native contiguous D16 layout checked by the caller.
    y = torch.empty_like(x)
    w = torch.empty_like(weights)
    i = torch.empty_like(ids)
    _mask_graph_inputs[(x.shape[0],)](
        active.reshape(1).view(torch.uint8), x.view(torch.int16), weights.view(torch.int32),
        ids, y.view(torch.int16), w.view(torch.int32), i, num_warps=4)
    return y, w, i
