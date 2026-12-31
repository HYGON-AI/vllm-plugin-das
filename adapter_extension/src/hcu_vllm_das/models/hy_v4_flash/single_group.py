# SPDX-License-Identifier: Apache-2.0
"""Skip the redundant group top-k when every expert belongs to one group."""

from types import MethodType

import torch
from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.model_executor.utils import maybe_disable_graph_partition
from vllm.platforms import current_platform

from .runtime import is_hcu_platform


@torch.compile(
    dynamic=True,
    backend=current_platform.simple_compile_backend,
    options=maybe_disable_graph_partition(current_platform.simple_compile_backend),
)
def _select(logits, bias, k, renormalize, scale, sorted_ids):
    # Keep the Core sigmoid, top-k order (including ties), normalization,
    # and scaling. Bias changes the selected IDs but never their weights.
    scores = logits.sigmoid()
    ids = torch.topk(scores + bias.unsqueeze(0), k=k, dim=-1, sorted=sorted_ids).indices
    weights = scores.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    if scale != 1.0:
        weights = weights * scale
    return weights.to(torch.float32), ids.to(torch.int32)


def _route(self, hidden_states, router_logits, indices_type, *, input_ids=None):
    if hidden_states.shape[0] != router_logits.shape[0]:
        raise ValueError("Token counts differ between hidden states and router logits")
    weights, ids = _select(
        router_logits, self.e_score_correction_bias, self.top_k,
        self.renormalize, self.routed_scaling_factor, envs.VLLM_BATCH_INVARIANT,
    )
    if self.skip_padding and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None:
            padding = padding[:ids.shape[0]].unsqueeze(1)
            weights = weights.masked_fill(padding, 0)
            ids = ids.masked_fill(padding, -1)
    return weights, ids


def bind_single_group(router):
    """Only simplify Core's native, biased, single-group sigmoid route.

    Preserve the router type and advertised routing method. Existing
    specialized implementations, including the fused decode router, own
    their full selection contracts.
    """
    if (not is_hcu_platform() or type(router) is not GroupedTopKRouter
            or getattr(router._compute_routing, "__func__", None)
            is not GroupedTopKRouter._compute_routing
            or router.num_expert_group != 1 or router.topk_group != 1
            or router.scoring_func != "sigmoid" or router.num_fused_shared_experts
            or router.e_score_correction_bias is None or router.global_num_experts < 2
            or rocm_aiter_ops.is_fused_moe_enabled()
            or (envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK
                and (current_platform.is_cuda() or current_platform.is_xpu()))):
        return
    router._compute_routing = MethodType(_route, router)
