# SPDX-License-Identifier: Apache-2.0
"""Device-side Core route preparation for packed expert providers."""

import torch


def map_packed_ep_expert_ids(topk_ids, expert_map):
    """Translate global ids only at the rank-local provider boundary."""
    local_ids = expert_map[topk_ids.clamp_min(0).long()]
    return torch.where(topk_ids >= 0, local_ids, -1)


def prepare_packed_provider_inputs(x, topk_weights, topk_ids):
    """Translate Core's padding slots to safe, zero-contribution vendor routes.

    Core uses -1 expert ids for padded tokens. The packed vendor sorter indexes
    expert counters directly and stores one slot per expert/token pair. Give
    padding slots distinct unused ids instead of duplicating an active expert.
    Unused hidden rows may contain NaNs; zero them before zero-weight routes
    are evaluated. Tensor predicates remain dynamic during Graph replay.
    """
    # This is a per-layer operation even for a tiny decode batch. Avoid a
    # sequence of eager sort/scan/gather kernels in the validated HCU geometry.
    # Larger shapes retain the Torch path rather than growing a K-by-K tile
    # or a whole hidden row without a bound.
    if (
        x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and 0 < x.shape[1] <= 8192
        and 0 < topk_ids.shape[-1] <= 32
    ):
        from .slimquant_packed_triton import prepare_provider_inputs

        return prepare_provider_inputs(x, topk_weights, topk_ids)
    valid = topk_ids >= 0
    # Core guarantees top-k <= expert count. Among the first top-k experts,
    # at least as many ids are unused as there are padding slots in this row.
    candidates = torch.arange(topk_ids.shape[-1], device=topk_ids.device)
    occupied = (topk_ids.unsqueeze(-1) == candidates).any(dim=1)
    unused_first = occupied.to(torch.int32).argsort(dim=-1)
    padding_position = ((~valid).cumsum(-1) - 1).clamp_min(0)
    padding_ids = unused_first.gather(-1, padding_position).to(topk_ids.dtype)
    return (
        torch.where(valid.any(-1, keepdim=True), x, 0),
        torch.where(valid, topk_weights, 0),
        torch.where(valid, topk_ids, padding_ids),
    )
