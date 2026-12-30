# SPDX-License-Identifier: Apache-2.0
"""Use the native AITER softmax router for Qwen4Exp packed DP experts."""

from functools import wraps

import torch
from vllm import envs
from vllm.distributed import get_dp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
)
from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock

from hcu_vllm_das.slimquant_packed_aiter import SlimQuantPackedAiterExperts


class HcuPackedDpSoftmaxRouter(FusedTopKRouter):
    def __init__(self, router):
        from aiter import topk_softmax

        super().__init__(
            top_k=router.top_k,
            global_num_experts=router.global_num_experts,
            scoring_func=router.scoring_func,
            renormalize=router.renormalize,
        )
        self._native_topk = topk_softmax

    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        rows = router_logits.shape[0]
        weights = torch.empty(
            (rows, self.top_k), dtype=torch.float32, device=router_logits.device
        )
        ids = torch.empty_like(weights, dtype=torch.int32)
        if rows:
            slots = torch.empty_like(ids)
            self._native_topk(weights, ids, slots, router_logits, self.renormalize)
            padding = _gather_padding_mask(rows)
            if padding is not None:
                weights.masked_fill_(padding[:, None], 0)
                ids.masked_fill_(padding[:, None], -1)
        return weights, ids.to(indices_type or torch.int32)


def _gather_padding_mask(rows):
    if not envs.VLLM_MOE_SKIP_PADDING or not is_forward_context_available():
        return None
    context = get_forward_context()
    if context.is_padding is None:
        return None

    group = get_dp_group()
    sizes = context.dp_metadata.get_chunk_sizes_across_dp_rank()
    local_rows = sizes[group.rank_in_group]
    if sum(sizes) != rows or context.is_padding.numel() < local_rows:
        raise RuntimeError("Qwen4Exp packed MoE padding does not match DP dispatch")
    # The native router consumes the dispatched rows. Collect their masks in
    # the same rank order as Core collects the hidden states and router logits.
    local_mask = context.is_padding[:local_rows].to(torch.uint8)
    return group.all_gatherv(local_mask, dim=0, sizes=sizes).to(torch.bool)


def install_qwen4_packed_dp_router():
    original = Qwen4ExpSparseMoeBlock.__init__
    if getattr(original, "_hcu_packed_dp_router", False):
        return

    @wraps(original)
    def initialize(self, vllm_config, prefix="", reduce_results=True):
        if (vllm_config.quant_config is None
                and vllm_config.parallel_config.tensor_parallel_size == 8):
            from ..quantization.qwen4_channel_fp8 import local_bf16_config

            vllm_config = local_bf16_config(vllm_config)
        original(self, vllm_config, prefix, reduce_results)
        runner = self.experts
        parallel = runner.moe_config.moe_parallel_config
        router = runner.router
        if (
            isinstance(runner.routed_experts.quant_method, SlimQuantPackedAiterExperts)
            and parallel.dp_size > 1
            and parallel.ep_size == parallel.dp_size
            and type(router) is FusedTopKRouter
            and router.scoring_func == "softmax"
        ):
            runner.router = HcuPackedDpSoftmaxRouter(router)

    initialize._hcu_packed_dp_router = True
    Qwen4ExpSparseMoeBlock.__init__ = initialize
