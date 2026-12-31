# SPDX-License-Identifier: Apache-2.0
"""Specialize Flash's single-group, biased sigmoid routing on HCU."""

import math
import os
from functools import lru_cache
from types import MethodType

import torch

from vllm.utils.torch_utils import direct_register_custom_op


def _native_ll_route(logits: torch.Tensor, bias: torch.Tensor, scale: float,
                     use_int64: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from .sigmoid_gate import flash_sigmoid_gate

    # Preserve Core's FP32 sigmoid before selection. Computing a different
    # approximation inside TopK can change experts at a near-tied boundary.
    scores = torch.sigmoid(logits)
    weights = torch.empty((logits.shape[0], 16), dtype=torch.float32, device=logits.device)
    ids = torch.empty((logits.shape[0], 16), device=logits.device,
                      dtype=torch.int64 if use_int64 else torch.int32)
    flash_sigmoid_gate(scores, bias, weights, ids, scale, precomputed=True)
    return weights, ids


def _native_ll_route_fake(logits, bias, scale, use_int64):
    return (logits.new_empty((logits.shape[0], 16)),
            logits.new_empty((logits.shape[0], 16),
                             dtype=torch.int64 if use_int64 else torch.int32))


direct_register_custom_op('hcu_hyv4_flash_ll_routing', _native_ll_route,
                          fake_impl=_native_ll_route_fake)


def _masked58(logits: torch.Tensor, bias: torch.Tensor, scale: float,
              use_int64: bool, padding: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
    from .masked58 import routed
    from .index_fusion import _hit
    if torch.cuda.is_current_stream_capturing():
        _hit('mask58_rows_'+str(logits.shape[0])+'_i'+('64' if use_int64 else '32'))
    return routed(logits,bias,scale,use_int64,padding)

def _fake58(logits,bias,scale,use_int64,padding):
    return _native_ll_route_fake(logits,bias,scale,use_int64)

direct_register_custom_op('hcu_hyv4_flash_ll_mask58',_masked58,fake_impl=_fake58)


def _routing_contract(router):
    scale = router.routed_scaling_factor
    return (
        router.global_num_experts == 512 and router.top_k == 16
        and router.num_expert_group == router.topk_group == 1
        and router.renormalize is True and router.scoring_func == "sigmoid"
        and router.num_fused_shared_experts == 0
        and type(scale) in (int, float) and math.isfinite(scale) and scale > 0
    )


def _single_group_topk(logits, bias, scale, use_sorted):
    # Core grouped_topk, with one group selecting itself. The mask would be
    # all true. Keep the same final torch.topk, including its tie/slot order.
    scores = logits.sigmoid()
    ids = torch.topk(scores + bias.unsqueeze(0), k=16, dim=-1, sorted=use_sorted)[1]
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    if scale != 1.0:
        weights = weights * scale
    return weights.to(torch.float32), ids.to(torch.int32)


@lru_cache(maxsize=1)
def _compiled_single_group():
    # Match Core's compilation policy, sharing one callable across all layers.
    from vllm.model_executor.utils import maybe_disable_graph_partition
    from vllm.platforms import current_platform

    backend = current_platform.simple_compile_backend
    return torch.compile(_single_group_topk, dynamic=True, backend=backend,
                         options=maybe_disable_graph_partition(backend))


def _compute_single_group(self, hidden_states, router_logits, indices_type, *, input_ids=None):
    from vllm import envs
    from vllm.forward_context import get_forward_context, is_forward_context_available

    assert hidden_states.size(0) == router_logits.size(0), "Number of tokens mismatch"
    weights, ids = self._hcu_flash_single_group(
        router_logits, self.e_score_correction_bias, self.routed_scaling_factor,
        envs.VLLM_BATCH_INVARIANT,
    )
    if self.skip_padding and envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None:
            padding = padding[:ids.shape[0]].unsqueeze(1)
            weights = weights.masked_fill(padding, 0)
            ids = ids.masked_fill(padding, -1)
    # BaseRouter captures logical IDs before EPLB mapping and dtype conversion.
    return weights, ids


def _can_route(router, hidden, logits, indices_type):
    bias = router.e_score_correction_bias
    row_limit = 128 if getattr(router, '_hcu_flash_native_ll', False) else 8192
    return (
        _routing_contract(router)
        and (indices_type in (None, torch.int32)
             or (indices_type == torch.int64 and getattr(router, '_hcu_flash_native_ll', False)))
        and isinstance(hidden, torch.Tensor) and isinstance(logits, torch.Tensor)
        and isinstance(bias, torch.Tensor) and hidden.ndim == logits.ndim == 2
        and 0 < logits.shape[0] <= row_limit and logits.shape[1] == 512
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
    if getattr(self, '_hcu_flash_native_ll', False):
        # This remains inside BaseRouter._compute_routing. The logical IDs
        # reach capture_fn and EPLB only after the original padding semantics.
        from .approved58 import ROWS58
        pad=get_forward_context().is_padding if is_forward_context_available() else None
        if (rows in ROWS58 and pad is not None and pad.dtype==torch.bool
                and pad.ndim==1 and pad.shape[0]>=rows and pad.stride(0)==1
                and pad.device==router_logits.device and os.getenv('DG_HY41_EP8')=='1'
                and os.getenv('VLLM_DISABLE_SHARED_EXPERTS_STREAM')=='1'
                and torch.cuda.get_device_properties(router_logits.device).gcnArchName.split(':')[0]=='gfx938'):
            return torch.ops.vllm.hcu_hyv4_flash_ll_mask58(
                router_logits,self.e_score_correction_bias,float(self.routed_scaling_factor),
                indices_type is None or indices_type==torch.int64,pad[:rows])
        weights, ids = torch.ops.vllm.hcu_hyv4_flash_ll_routing(
            router_logits, self.e_score_correction_bias, float(self.routed_scaling_factor),
            indices_type is None or indices_type == torch.int64)
    else:
        weights = torch.empty((rows, 16), dtype=torch.float32, device=router_logits.device)
        ids = torch.empty((rows, 16), dtype=torch.int32, device=router_logits.device)
        self._hcu_flash_fused_gate(
            router_logits, self.e_score_correction_bias, weights, ids,
            self.routed_scaling_factor,
        )
    # The owned LL transport accepts -1 IDs and must suppress inactive DP
    # and Graph padding rows, even if Core's generic backend capability did
    # not set skip_padding. Their attention outputs need not be finite.
    mask_padding = (getattr(self, '_hcu_flash_native_ll', False)
                    or (self.skip_padding and envs.VLLM_MOE_SKIP_PADDING))
    if mask_padding and is_forward_context_available():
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
    from .w4a8 import HYV4FlashW4A8Config

    if (type(router) is not GroupedTopKRouter or not _routing_contract(router)
            or envs.VLLM_BATCH_INVARIANT or not torch.cuda.is_available()):
        return
    cfg = get_current_vllm_config()
    p = cfg.parallel_config
    topology = (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size)
    extra = cfg.additional_config or {}
    if (extra.get('hyv4_flash_single_group', False) is True and topology == (1, 1, 1, 16, 1)
            and p.enable_expert_parallel and not p.enable_elastic_ep
            and p.all2all_backend == 'deepep_high_throughput'
            and cfg.model_config.hf_text_config.model_type == 'hy_v4_flash'
            and cfg.kernel_config.moe_backend == 'deep_gemm_mega_moe'
            and extra.get('hy4_flash_megamoe') is True):
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.distributed import get_ep_group
        from vllm.logger import init_logger

        from .megamoe_w4a8 import FlashMegaMoEConfig

        if (isinstance(quant_config, FlashMegaMoEConfig) and get_ep_group().world_size == 16
                and router.e_score_correction_bias is not None
                and router._compute_routing.__func__ is GroupedTopKRouter._compute_routing
                and not rocm_aiter_ops.is_fused_moe_enabled()):
            router._hcu_flash_single_group = _compiled_single_group()
            router._compute_routing = MethodType(_compute_single_group, router)
            init_logger(__name__).info_once(
                "Flash PCP16/EP16 MegaMoE single-group routing enabled: E=512 topk=16")
        return
    native_ll = (
        os.environ.get('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS') == '1'
        and isinstance(quant_config, HYV4FlashW4A8Config)
        and getattr(cfg.model_config.hf_text_config, 'flash_deepep_native1536', False) is True
        and topology == (1, 1, 16 if os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1' else 8, 1, 1)
        and p.enable_expert_parallel
        and p.all2all_backend == 'deepep_low_latency')
    legacy = (isinstance(quant_config, HYV4FlashAiterW4A8Config)
              and topology == (4, 1, 1, 1, 1) and not p.enable_expert_parallel)
    if (not (legacy or native_ll) or p.enable_eplb or p.enable_elastic_ep):
        return
    offload = cfg.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        return
    props = torch.cuda.get_device_properties()
    worker = (props.gcnArchName.split(":")[0], props.multi_processor_count)
    if worker != (("gfx938", 64) if native_ll else ("gfx936", 80)):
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
    router._hcu_flash_native_ll = native_ll
    router._compute_routing = MethodType(_compute_routing, router)
    from vllm.logger import init_logger

    init_logger(__name__).info_once(
        "Flash HCU stable sigmoid routing enabled: E=512 topk=16 native_LL=%s", native_ll)
