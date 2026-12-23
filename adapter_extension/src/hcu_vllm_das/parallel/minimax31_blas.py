# SPDX-License-Identifier: Apache-2.0
"""Select native hipBLASLt plans for gfx938 W8A8 projections."""
from functools import cache
import warnings

# Candidates for small-row overrides and explicitly bound VERIFY plans.
VERIFY_SOLUTIONS = (27278, 27301, 27290, 27223)


@cache
def _solution(device, m, k):
    """Return a checked solution ID, or None if no compatible plan exists."""
    import torch
    from lightop.minimax31_decode_lt import _library

    lib = _library(None)
    left = torch.ones(6144, device=device, dtype=torch.float32)
    right = torch.ones(m, device=device, dtype=torch.float32)
    with torch.cuda.device_of(left):
        return _select(lib, m, k, left.data_ptr(), right.data_ptr())


def _select(lib, m, k, channel_ptr, token_ptr):
    plan = lib.create_plan(6144, m, k, channel_ptr, token_ptr, 0)
    if not plan:
        return None
    try:
        available = {lib.solution_id(plan, i) for i in range(lib.plan_count(plan))
                     if lib.solution_workspace(plan, i) == 0}
        if not available:
            return None
        if m > 96:
            # getAllAlgos enumeration order is unrelated to the BLAS default.
            from .minimax31_blas_heuristic import default_solution

            solution = default_solution(lib, 6144, m, k, channel_ptr, token_ptr)
            return solution if solution in available else None

        preferred = 27223 if m <= 32 else 27290 if m <= 64 else 27301
        for solution in (preferred, *VERIFY_SOLUTIONS):
            if solution in available:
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

    # LightOp 0.6.0's generic channelwise wrapper reports True even when
    # submission fails. project checks run_plan and propagates failures.
    from lightop.minimax31_decode_lt import project

    return project(None, weight.t(), channel_scales, q, token_scales, solution)
