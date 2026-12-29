# SPDX-License-Identifier: Apache-2.0
"""Explicit HCU AITER for ordinary, resident CT channel-FP8 routed experts."""
from dataclasses import replace

import torch
from hcu_adapter.bridges.vllm_capabilities import use_local_aiter_moe
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterFp8ChannelExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoEKernelOracle, Fp8MoeBackend, make_fp8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticChannelSym

from ..adapter_api import adapter_module
from ..moe import aiter_fp8
from ..moe.packed_reload import require_update_preflight
from . import deepseek_v3_fp8_policy as policy
from .channel_fp8_linear import is_channel_fp8

logger = init_logger(__name__)


def _supported_device():
    from vllm.platforms import current_platform

    if current_platform.device_name != "hcu" or not torch.version.hip or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    # FP8 weights have a narrower qualification than the common AITER policy.
    return arch == "gfx938" and use_local_aiter_moe(arch, "aiter")


def _pure_tp(p):
    return (not p.use_ep and p.ep_size == p.dp_size == p.pcp_size == p.sp_size == 1
            and not p.enable_eplb and 0 <= p.tp_rank < p.tp_size)


def channel_method(config, layer, prefix):
    moe = layer.moe_config
    if (moe.moe_backend != "aiter" or not _pure_tp(moe.moe_parallel_config)
            or config.online_quantization_config is not None or config.transform_config is not None
            or config.kv_cache_scheme is not None or moe.in_dtype != torch.bfloat16
            or moe.activation != MoEActivation.SILU or not moe.is_act_and_mul
            or moe.has_bias or moe.is_lora_enabled or layer.apply_router_weight_on_input
            or moe.num_logical_experts != moe.num_experts or moe.num_experts != moe.num_local_experts
            or moe.hidden_dim != moe.hidden_dim_unpadded
            or moe.intermediate_size_per_partition != moe.intermediate_size_per_partition_unpadded
            or moe.require_partial_expert_execution or moe.is_fused_shared_expert_requested
            or any(getattr(obj, name, None) is not None for obj in (layer, moe)
                   for name in ("swiglu_alpha", "swiglu_beta", "swiglu_limit"))
            or adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe")
            or not _supported_device() or AiterFp8ChannelExperts._supports_current_device()
            or Fp8MoEKernelOracle.maybe_skip_for_requantization_source() is not None):
        return None
    context = get_current_vllm_config_or_none()
    if (context is None or context.parallel_config.pipeline_parallel_size != 1
            or context.load_config.load_format not in ("auto", "safetensors")):
        return None
    offload = context.offload_config
    if offload and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        return None
    config._add_fused_moe_to_target_scheme_map()
    projections = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
    scheme = config.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
    if not is_channel_fp8(scheme):
        return None
    if any(config.get_scheme_dict(layer, f"{prefix}.{index}.{proj}") != scheme
           for index in range(moe.num_logical_experts) for proj in projections):
        raise ValueError("AITER channel FP8 requires uniform, non-ignored expert projections")
    return CTChannelFp8Method(scheme, moe, context.compilation_config.cudagraph_capture_sizes)


def _plan(problem, tokens):
    return aiter_fp8.shared_config(replace(problem, tokens=tokens), solution_type=None)


class CTChannelFp8Experts(AiterFp8ChannelExperts):
    _supports_current_device = staticmethod(_supported_device)
    _supports_parallel_config = staticmethod(_pure_tp)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != self.problem.experts
                or expert_map is not None or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError("Unsupported AITER channel FP8 routing or activation")
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale))
        tokens = hidden_states.shape[0]
        if tokens:
            aiter_fp8.run(hidden_states, topk_weights, topk_ids, self.prepared,
                          _plan(self.problem, tokens), output=output)


class CTChannelFp8Method(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, scheme, moe, sizes):
        require_update_preflight()
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = scheme["weights"], scheme["input_activations"]
        self.weight_block_size = None
        self.weight_quant_key = kFp8StaticChannelSym
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = CTChannelFp8Experts
        self.problem = aiter_fp8.Problem(
            1, moe.num_local_experts, 2 * moe.intermediate_size_per_partition,
            moe.hidden_dim, moe.hidden_dim, moe.experts_per_token, moe.in_dtype, architecture="gfx938",
        )
        self._sizes = tuple(sizes or ())
        self.prepared = None

    def validate_weight_update(self, layer, *, operation):
        raise NotImplementedError(f"AITER channel FP8 requires restart for {operation}")

    def process_weights_after_loading(self, layer):
        policy.check_health()
        weights = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if self.prepared is not None:
            self.prepared.validate_bindings(weights)
            return
        if (not _supported_device() or weights[0].device.index != torch.cuda.current_device()
                or layer.expert_map is not None):
            raise ValueError("AITER channel FP8 requires resident local TP weights")
        selected = _plan(self.problem, 1)
        for tokens in (self.moe.max_num_tokens, *self._sizes):
            if (1 < tokens <= self.moe.max_num_tokens
                    and _plan(self.problem, tokens).layout_key != selected.layout_key):
                raise ValueError(f"Incompatible AITER channel FP8 layout at M={tokens}")
        self.prepared = aiter_fp8.prepare_weights(*weights, selected).copy_into(weights)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_fp8_moe_kernel(
            self.moe_quant_config, self.moe, self.experts_cls, self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = self.moe_kernel.fused_experts
        experts.problem, experts.prepared = self.problem, self.prepared
        logger.info_once("HCU CT channel FP8 AITER prepared E=%d H=%d I=%d topk=%d TP=%d (%s)",
                         self.problem.experts, self.problem.k, self.problem.n1 // 2,
                         self.problem.topk, self.moe.tp_size, selected.provenance)
