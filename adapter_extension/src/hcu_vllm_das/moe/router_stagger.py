# SPDX-License-Identifier: Apache-2.0
"""Instance-owned router projection and qualified 384-expert Top-6 dispatch."""
from types import MethodType

import torch

from ..adapter_api import optional_adapter_module
from ..environment import _flag, fp8_fusions_enabled


def _topk_enabled():
    return fp8_fusions_enabled() and _flag('HCU_VLLM_TOPK_384_K6', default=True)


def _topk_contract(module):
    # v1 loses bias rounding, and v2 can break native ties at the sixth ID.
    return (getattr(module, 'TOPK_384_K6_CONTRACT_VERSION', 0) == 3
            and callable(getattr(module, 'supported_topk_384_k6', None))
            and callable(getattr(module, 'fused_topk_bias_384_k6', None)))


def _eligible_topk(router, method):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter

    return (type(router) is FusedTopKBiasRouter
            and method is FusedTopKBiasRouter._compute_routing
            and router.global_num_experts == 384 and router.top_k == 6
            and router.scoring_func == 'sqrtsoftplus'
            and router._hash_indices_table is None
            and router.num_fused_shared_experts == 0)


def _compute_routing(router, hidden_states, router_logits, indices_type, *,
                     input_ids=None, static_map=None):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import _get_padding_mask

    original, module = router._hcu_topk_384_k6_binding
    if (_topk_enabled() and _topk_contract(module)
            and _eligible_topk(router, original.__func__)
            and router_logits.ndim == 2 and hidden_states.ndim == 2
            and hidden_states.device == router_logits.device
            and hidden_states.shape[0] == router_logits.shape[0]
            # Core's HIP ABI requires FP32 for both bias pointers, including
            # vision bias when sentinel routing is disabled.
            and (router.e_score_correction_bias is None
                 or router.e_score_correction_bias.dtype == torch.float32)
            and (router.bias_vl is None
                 or (router.bias_vl.dtype == torch.float32 and input_ids is not None))):
        options = dict(
            scoring_func=router.scoring_func, topk=router.top_k,
            renormalize=router.renormalize,
            routed_scaling_factor=router.routed_scaling_factor,
            indices_dtype=indices_type,
            # Core trims a long mask. Preserve a short/malformed mask so the
            # provider refuses it and the original path reports its error.
            is_padding=_get_padding_mask(router_logits.shape[0]),
            input_ids=input_ids,
            bias_vl=router.bias_vl.data if router.bias_vl is not None else None,
            image_sentinel_lo=router.image_sentinel_lo,
        )
        bias = (router.e_score_correction_bias.data
                if router.e_score_correction_bias is not None else None)
        if module.supported_topk_384_k6(router_logits, bias, **options):
            if static_map is not None:
                options['logical_to_physical'] = static_map
            return module.fused_topk_bias_384_k6(router_logits, bias, **options)
    if static_map is not None:
        return None  # Let Core run the complete logical routing + EPLB path.
    return original(hidden_states, router_logits, indices_type, input_ids=input_ids)


def _select_static(router, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    original, inverse = router._hcu_static_topk
    # Logical capture must run before remapping. In the fast path the
    # returned IDs are physical already, so bypass Core's second lookup.
    if router.capture_fn is None:
        result = _compute_routing(router, hidden_states, router_logits, topk_indices_dtype,
                                  input_ids=input_ids, static_map=inverse)
        if result is not None:
            return result
    return original(hidden_states, router_logits, topk_indices_dtype, input_ids=input_ids)


def bind_static_topk(router):
    """Fuse a validated single-replica map when the adapter supports it."""
    binding = getattr(router, '_hcu_topk_384_k6_binding', None)
    if binding is None or not getattr(binding[1], 'TOPK_384_K6_STATIC_MAP', False):
        return
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    if (getattr(router._select_experts, '__func__', None) is not BaseRouter._select_experts
            or getattr(router._compute_routing, '__func__', None) is not _compute_routing):
        return
    inverse = router.eplb_state.logical_to_physical_map[:, 0]
    router._hcu_static_topk = (router._select_experts, inverse)
    router._select_experts = MethodType(_select_static, router)


def bind_topk_router(moe):
    """Bind the router owned by this MoERunner; Core classes stay untouched."""
    if not _topk_enabled():
        return False
    router = getattr(getattr(moe, 'experts', None), 'router', None)
    if getattr(router, '_hcu_topk_384_k6_binding', None) is not None:
        return getattr(router._compute_routing, '__func__', None) is _compute_routing
    original = getattr(router, '_compute_routing', None)
    if not _eligible_topk(router, getattr(original, '__func__', None)):
        return False
    module = optional_adapter_module('hcu_adapter.kernels.fused_topk_bias_384_triton')
    if module is None or not _topk_contract(module):
        return False
    router._hcu_topk_384_k6_binding = (original, module)
    router._compute_routing = MethodType(_compute_routing, router)
    return True


def _eligible(gate):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    if type(gate) is not GateLinear:
        return False
    expected = getattr(GateLinear, '_vllm_hcu_original_forward', GateLinear.forward)
    current = GateLinear.forward
    known_forward = (current is expected or (
        getattr(current, '_vllm_hcu_nn_layout_wrapper', False)
        and getattr(current, '__wrapped__', None) is expected))
    return (known_forward and getattr(gate.forward, '__func__', None) is current
            and gate.is_unquantized and gate.allow_cublas_router_gemm
            and not gate.is_gfx950 and gate.bias is None
            and gate.out_dtype == torch.float32
            and not getattr(gate, '_vllm_hcu_deepseek_v4_gate', False)
            and not any(getattr(gate, name, False) for name in (
                'allow_ll_bf16_gemm', 'allow_fp32_router_gemm',
                'allow_ll_fp32w_gemm', 'allow_bf16x3_router_gemm',
                'allow_rocm_bf16x3_router_gemm')))


def _forward(gate, x):
    original, module = gate._hcu_stagger_router_binding
    # Re-evaluate mutable output / backend policy and tensor metadata. A new
    # weight allocation or an in-place checkpoint reload reads live weights.
    if fp8_fusions_enabled() and _eligible_bound(gate):
        if getattr(gate, '_hcu_decode_split_k', False) and x.shape[0] in (6, 12):
            projected = module.project_decode(x, gate.weight)
            if projected is not None:
                return gate._return(projected)
        if module.supported(x, gate.weight):
            return gate._return(module.project(x, gate.weight))
    return original(x)


def _eligible_bound(gate):
    return (gate.is_unquantized and gate.allow_cublas_router_gemm
            and gate.bias is None and gate.out_dtype == torch.float32
            and not gate.is_gfx950
            and not getattr(gate, '_vllm_hcu_deepseek_v4_gate', False)
            and not any(getattr(gate, name, False) for name in (
                'allow_ll_bf16_gemm', 'allow_fp32_router_gemm',
                'allow_ll_fp32w_gemm', 'allow_bf16x3_router_gemm',
                'allow_rocm_bf16x3_router_gemm')))


def bind_router(config, moe):
    """Bind at the existing owned decoder seam without changing Core classes."""
    if not fp8_fusions_enabled():
        return False
    p = config.parallel_config
    if (p.tensor_parallel_size != 1 or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1):
        return False
    topk_bound = bind_topk_router(moe)
    gate = getattr(moe, 'gate', None)
    if getattr(gate, '_hcu_stagger_router_binding', None) is not None:
        return getattr(gate.forward, '__func__', None) is _forward
    if not _eligible(gate):
        return topk_bound
    module = optional_adapter_module('hcu_adapter.kernels.router_stagger_triton')
    if module is None:
        return topk_bound
    # M=6/12 is qualified only for one/two fixed DSpark5 verification groups.
    spec = getattr(config, 'speculative_config', None)
    if (_flag('HCU_DSV41_DECODE_GATE_SPLIT_K', default=False)
            and getattr(spec, 'method', None) == 'dspark'
            and getattr(spec, 'num_speculative_tokens', None) == 5
            and not getattr(spec, 'enable_adaptive_verification', False)
            and p.data_parallel_size == 8 and p.enable_expert_parallel
            and p.pipeline_parallel_size == 1 and hasattr(module, 'project_decode')):
        gate._hcu_decode_split_k = True
    gate._hcu_stagger_router_binding = (gate.forward, module)
    gate.forward = MethodType(_forward, gate)
    return True
