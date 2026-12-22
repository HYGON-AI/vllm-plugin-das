# SPDX-License-Identifier: Apache-2.0
"""Select native hipBLASLt plans for gfx938 W8A8 projections."""
from functools import cache
import warnings

# Zero-workspace TN tiles for A=weights and B=tokens, widest first.
VERIFY_SOLUTIONS = (27278, 27301, 27290, 27223)


@cache
def _solution(device, m, k):
    """Select a qualified zero-workspace tile for this exact shape."""
    import torch
    from lightop.minimax31_decode_lt import _library

    lib = _library(None)
    left = torch.ones(6144, device=device, dtype=torch.float32)
    right = torch.ones(m, device=device, dtype=torch.float32)
    plan = lib.create_plan(6144, m, k, left.data_ptr(), right.data_ptr(), 0)
    if not plan:
        return None
    try:
        eligible = {lib.solution_id(plan, i) for i in range(lib.plan_count(plan))
                    if lib.solution_workspace(plan, i) == 0}
        # Choose a tile covering the local row count with minimal padding.
        # Use the widest tile for larger projections. There is no M whitelist.
        preferred = 27223 if m <= 32 else 27290 if m <= 64 else 27301 if m <= 96 else 27278
        for solution in (preferred, *VERIFY_SOLUTIONS):
            if solution in eligible:
                return solution
    finally:
        lib.destroy_plan(plan)
    return None


def native_mm(q, weight, token_scales, channel_scales):
    """BLAS A is the weight and B is the activation. Store contiguous [M,N]."""
    if weight.shape != (q.size(1), 6144) or weight.stride() != (1, q.size(1)):
        raise ValueError("Expected MiniMax KN weight view with N=6144")
    solution = _solution(q.device, *q.shape)
    if solution is None:
        # The legacy channelwise wrapper can return success for unsupported
        # layouts. Preserve native scale order using the local INT8 kernel.
        from .minimax31_w8a8_direct import scaled_mm_row_major

        warnings.warn(f"No qualified hipBLASLt plan for M={q.size(0)}, K={q.size(1)} "
                      "using MiniMax Triton W8A8", RuntimeWarning, stacklevel=2)
        return scaled_mm_row_major(q, weight, token_scales, channel_scales)
    from lightop.minimax31_decode_lt import project

    return project(None, weight.t(), channel_scales, q, token_scales, solution)
