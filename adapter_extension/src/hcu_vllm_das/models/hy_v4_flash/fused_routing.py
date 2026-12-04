# SPDX-License-Identifier: Apache-2.0
"""Reuse AITER's gate for Flash's single-group, biased sigmoid routing."""

import math
from types import MethodType

import torch


def _routing_contract(router):
    scale = router.routed_scaling_factor
    return (
        router.global_num_experts == 512 and router.top_k == 16
        and router.num_expert_group == router.topk_group == 1
        and router.renormalize is True and router.scoring_func == "sigmoid"
        and router.num_fused_shared_experts == 0
        and type(scale) in (int, float) and math.isfinite(scale) and scale > 0
    )


def _can_route(router, hidden, logits, indices_type):
    bias = router.e_score_correction_bias
    return (
        _routing_contract(router) and indices_type in (None, torch.int32)
        and isinstance(hidden, torch.Tensor) and isinstance(logits, torch.Tensor)
        and isinstance(bias, torch.Tensor) and hidden.ndim == logits.ndim == 2
        and 0 < logits.shape[0] <= 8192 and logits.shape[1] == 512
        and hidden.shape == (logits.shape[0], 1536) and bias.shape == (512,)
        and hidden.dtype == torch.bfloat16 and logits.dtype == bias.dtype == torch.float32
        and hidden.device == logits.device == bias.device and logits.is_cuda
        and hidden.is_contiguous() and logits.is_contiguous() and bias.is_contiguous()
    )


def _compute_routing(self, hidden_states, router_logits, indices_type, *, input_ids=None):
    if not _can_route(self, hidden_states, router_logits, indices_type):
        return self._hcu_flash_original_routing(
            self, hidden_states, router_logits, indices_type, input_ids=input_ids,
        )
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available

    rows = router_logits.shape[0]
    weights = torch.empty((rows, 16), dtype=torch.float32, device=router_logits.device)
    ids = torch.empty((rows, 16), dtype=torch.int32, device=router_logits.device)
    # The vendor gate admits at most 32 experts per group. Selecting all 16
    # groups leaves all 512 experts eligible, matching Flash's single group.
    self._hcu_flash_fused_gate(
        router_logits, self.e_score_correction_bias, weights, ids,
        16, 16, 16, 0, 1.0,
    )
    # With no fused shared expert, this vendor gate normalizes but does not
    # apply routed_scaling_factor. Keep that factor owned by routing, once.
    if self.routed_scaling_factor != 1.0:
        weights = weights * self.routed_scaling_factor
    if self.skip_padding and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None:
            padding = padding[:rows].unsqueeze(1)
            weights = weights.masked_fill(padding, 0)
            ids = ids.masked_fill(padding, -1)
    return weights, ids


def bind_native_fused_router(router, quant_config):
    from vllm import envs
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter

    from .aiter_w4a8_moe import HYV4FlashAiterW4A8Config

    if (type(router) is not GroupedTopKRouter or not _routing_contract(router)
            or not isinstance(quant_config, HYV4FlashAiterW4A8Config)
            or envs.VLLM_BATCH_INVARIANT or not torch.cuda.is_available()):
        return
    cfg = get_current_vllm_config()
    p = cfg.parallel_config
    if ((p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size,
         p.prefill_context_parallel_size, p.decode_context_parallel_size) != (4, 1, 1, 1, 1)
            or p.enable_expert_parallel or p.enable_eplb or p.enable_elastic_ep):
        return
    offload = cfg.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        return
    props = torch.cuda.get_device_properties()
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx936", 80):
        return
    from aiter.ops.topk import moe_fused_gate
    from hcu_adapter._base import Missing

    if isinstance(moe_fused_gate, Missing) or not callable(moe_fused_gate):
        return
    if hasattr(router, "_hcu_flash_original_routing"):
        if router._compute_routing.__func__ is not _compute_routing:
            raise RuntimeError("Flash grouped-router instance ownership changed")
        return
    if router._compute_routing.__func__ is not GroupedTopKRouter._compute_routing:
        return
    router._hcu_flash_original_routing = router._compute_routing.__func__
    router._hcu_flash_fused_gate = moe_fused_gate
    router._compute_routing = MethodType(_compute_routing, router)
    from vllm.logger import init_logger

    init_logger(__name__).info_once("Flash native AITER fused sigmoid routing enabled: E=512 topk=16")
