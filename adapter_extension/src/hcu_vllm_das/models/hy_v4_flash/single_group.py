# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Skip the redundant group top-k when every expert belongs to one group."""

from __future__ import annotations

from functools import lru_cache
from types import MethodType

import torch

from ...environment import optional_custom_ops_allowed
from .runtime import is_hcu_platform


def _select_impl(logits, bias, k, renormalize, scale, sorted_ids):
    # Keep the Core sigmoid (in FP32), top-k order (including ties),
    # normalization, and scaling. Bias changes the selected IDs only.
    scores = logits.float().sigmoid()
    ids = torch.topk(
        scores + bias.float().unsqueeze(0), k=k, dim=-1, sorted=sorted_ids
    ).indices
    weights = scores.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    if scale != 1.0:
        weights = weights * scale
    return weights.to(torch.float32), ids.to(torch.int32)


@lru_cache(maxsize=1)
def _compiled_select():
    from vllm.model_executor.utils import maybe_disable_graph_partition
    from vllm.platforms import current_platform

    backend = current_platform.simple_compile_backend
    return torch.compile(
        _select_impl,
        dynamic=True,
        backend=backend,
        options=maybe_disable_graph_partition(backend),
    )


def _route(self, hidden_states, router_logits, indices_type, *, input_ids=None):
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        get_moe_padding_mask,
    )

    if hidden_states.shape[0] != router_logits.shape[0]:
        raise ValueError("Token counts differ between hidden states and router logits")
    weights, ids = _compiled_select()(
        router_logits,
        self.e_score_correction_bias,
        self.top_k,
        self.renormalize,
        self.routed_scaling_factor,
        envs.VLLM_BATCH_INVARIANT,
    )
    if getattr(self, "masks_padding", getattr(self, "skip_padding", False)):
        padding = get_moe_padding_mask(router_logits.shape[0])
        if padding is not None:
            padding = padding.unsqueeze(1)
            weights = weights.masked_fill(padding, 0)
            ids = ids.masked_fill(padding, -1)
    if indices_type is not None and ids.dtype != indices_type:
        ids = ids.to(indices_type)
    return weights, ids


def bind_single_group(router) -> bool:
    """Only simplify Core's native, biased, single-group sigmoid route.

    Preserve the router type and advertised routing method. Existing
    specialized implementations, including the fused decode router, own
    their full selection contracts.
    """
    if not optional_custom_ops_allowed() or not is_hcu_platform():
        return False
    try:
        from vllm import envs
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            GroupedTopKRouter,
        )
        from vllm.platforms import current_platform
    except ImportError:
        return False
    if (
        type(router) is not GroupedTopKRouter
        or getattr(router._compute_routing, "__func__", None)
        is not GroupedTopKRouter._compute_routing
        or router.num_expert_group != 1
        or router.topk_group != 1
        or router.scoring_func != "sigmoid"
        or router.num_fused_shared_experts
        or router.e_score_correction_bias is None
        or router.global_num_experts < 2
        or rocm_aiter_ops.is_fused_moe_enabled()
        or (
            envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK
            and (current_platform.is_cuda() or current_platform.is_xpu())
        )
    ):
        return False
    router._compute_routing = MethodType(_route, router)
    return True


__all__ = ["bind_single_group", "_select_impl", "_route"]
