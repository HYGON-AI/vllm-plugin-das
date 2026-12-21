# SPDX-License-Identifier: Apache-2.0
"""Specialize Flash's single-group, biased sigmoid routing on HCU."""

import math
import os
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
    self._hcu_flash_fused_gate(
        router_logits, self.e_score_correction_bias, weights, ids,
        self.routed_scaling_factor,
    )
    if self.skip_padding and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None:
            padding = padding[:rows].unsqueeze(1)
            weights = weights.masked_fill(padding, 0)
            ids = ids.masked_fill(padding, -1)
    # Only record a successful D4 launch during stream capture. Dynamo must
    # neither trace a capture query nor guard on a mutable diagnostics set.
    if (not torch.compiler.is_compiling()
            and hasattr(self, "_hcu_d4_router_capture_rows")
            and torch.cuda.is_current_stream_capturing()):
        self._hcu_d4_router_capture_rows.add(rows)
    return weights, ids


def _d4_router_enabled(cfg):
    if os.environ.get("HCU_HY4_FLASH_D4_FUSED_ROUTER") != "1":
        return False
    from .tp_dp_dfly_graph import enabled as dfly_graph_enabled
    from .tp_dp_graph import native_pd_consumer_requested

    spec = cfg.speculative_config
    return (
        spec is not None and spec.method == "dfly" and spec.num_speculative_tokens == 5
        and not getattr(spec, "enable_adaptive_verification", False)
        and getattr(spec, "num_speculative_tokens_per_batch_size", None) is None
        and cfg.attention_config.hisparse_config is None
        and cfg.cache_config.cache_dtype == "fp8_ds_mla"
        and cfg.compilation_config.cudagraph_mode.name == "FULL_AND_PIECEWISE"
        and native_pd_consumer_requested(cfg) and dfly_graph_enabled(cfg)
    )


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
    topology = (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size)
    d4 = topology == (2, 1, 2, 1, 1)
    if p.enable_expert_parallel or p.enable_eplb or p.enable_elastic_ep:
        return
    if topology != (4, 1, 1, 1, 1) and not (d4 and _d4_router_enabled(cfg)):
        return
    offload = cfg.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        return
    props = torch.cuda.get_device_properties()
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx936", 80):
        return
    from .sigmoid_gate import flash_sigmoid_gate
    if hasattr(router, "_hcu_flash_original_routing"):
        if router._compute_routing.__func__ is not _compute_routing:
            raise RuntimeError("Flash grouped-router instance ownership changed")
        return
    if router._compute_routing.__func__ is not GroupedTopKRouter._compute_routing:
        return
    router._hcu_flash_original_routing = router._compute_routing.__func__
    router._hcu_flash_fused_gate = flash_sigmoid_gate
    if d4:
        router._hcu_d4_router_capture_rows = set()
    router._compute_routing = MethodType(_compute_routing, router)
    from vllm.logger import init_logger

    init_logger(__name__).info_once("Flash HCU stable sigmoid routing enabled: E=512 topk=16")
