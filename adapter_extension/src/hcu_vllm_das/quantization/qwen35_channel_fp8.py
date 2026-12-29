# SPDX-License-Identifier: Apache-2.0
"""Bind Qwen3.5 channel-FP8 IPC weights to native AITER."""

from dataclasses import replace

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterFp8ChannelExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.platforms import current_platform

from ..adapter_api import adapter_module
from ..moe import aiter_fp8

logger = init_logger(__name__)
_A3B = aiter_fp8.Problem(
    tokens=1,
    experts=256,
    n1=1024,
    n2=2048,
    k=2048,
    topk=8,
    dtype=torch.bfloat16,
    architecture="gfx938",
)

_A10B = replace(_A3B, n1=512, n2=3072, k=3072)

# Key by TP size and rank-local expert dimensions. The checkpoint has the
# same 256 routed experts on each TP rank for both profiles.
_PROFILES = {
    (1, 2048, 512): _A3B,
    (4, 3072, 256): _A10B,
}


def _is_gfx938():
    return (
        current_platform.device_name == "hcu"
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(torch.cuda.current_device())
        .gcnArchName.split(":")[0] == "gfx938"
    )


def resolve_aiter_config(problem, tokens):
    request = replace(problem, tokens=tokens)
    config = aiter_fp8.shared_config(request, use_shuffle=False, solution_type=None)
    vendor = config.vendor_config
    # A10B TP4 IPC binds canonical tensors. Some AITER builds return shuffled
    # MOE_C even for a raw lookup. Resolve the qualified raw plan before launch.
    if (
        problem == _A10B
        and (vendor.need_shuffle or vendor.need_shuffle_scale)
        and vendor.solution_type == "moe_c"
    ):
        config = aiter_fp8.shared_config(request, use_shuffle=False, solution_type="triton")
    if config.vendor_config.need_shuffle or config.vendor_config.need_shuffle_scale:
        raise ValueError("Qwen3.5 AITER requires canonical expert tensors")
    return config


class Qwen35ChannelFp8Experts(AiterFp8ChannelExperts):
    _supports_current_device = staticmethod(_is_gfx938)

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        self.problem = None
        self.prepared = None

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):
        if (
            activation != MoEActivation.SILU
            or global_num_experts != self.moe_config.num_logical_experts
            or expert_map is not None
            or a1q_scale is not None
            or a2_scale is not None
            or expert_tokens_meta is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("Unsupported Qwen3.5 FP8 AITER routing or activation")
        if self.prepared is None:
            raise RuntimeError("Qwen3.5 FP8 AITER weights have not been bound")

        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        self.prepared.validate_bindings(
            (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale)
        )
        config = resolve_aiter_config(self.problem, tokens)
        aiter_fp8.run(
            hidden_states, topk_weights, topk_ids, self.prepared,
            config, output=output,
        )


class Qwen35ChannelFp8Method(CompressedTensorsW8A8Fp8MoEMethod):
    supports_pre_processed_weights = True

    def __init__(self, weight_quant, input_quant, moe):
        parallel = moe.moe_parallel_config
        problem = _PROFILES.get(
            (parallel.tp_size, moe.hidden_dim, moe.intermediate_size_per_partition)
        )
        if (
            problem is None
            or moe.moe_backend != "aiter"
            or moe.in_dtype != problem.dtype
            or moe.activation != MoEActivation.SILU
            or not moe.is_act_and_mul
            or moe.has_bias
            or moe.is_lora_enabled
            or parallel.dp_size != 1
            or parallel.pcp_size != 1
            or parallel.sp_size != 1
            or parallel.use_ep
            or parallel.enable_eplb
            or moe.num_logical_experts != problem.experts
            or moe.experts_per_token != problem.topk
        ):
            raise ValueError("Qwen3.5 FP8 IPC requires a supported BW1100 AITER TP profile")
        if adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe"):
            raise ValueError("Qwen3.5 FP8 AITER is disabled")

        CompressedTensorsMoEMethod.__init__(self, moe)
        self.problem = problem
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.weight_block_size = None
        self.block_quant = False
        self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Qwen35ChannelFp8Experts

    def process_weights_after_loading(self, layer):
        if (
            not _is_gfx938()
            or layer.apply_router_weight_on_input
            or layer.expert_map is not None
            or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
            or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
            or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
        ):
            raise ValueError("Invalid gfx938 Qwen3.5 FP8 AITER configuration")

        config = resolve_aiter_config(self.problem, 1)
        # The selected native layout uses the canonical registered parameters.
        # Rebind the per-process kernel after attaching the mapped tensors.
        prepared = aiter_fp8.prepare_weights(
            layer.w13_weight, layer.w2_weight,
            layer.w13_weight_scale, layer.w2_weight_scale, config,
        )
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_fp8_moe_kernel(
            self.moe_quant_config, self.moe, self.experts_cls, self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = self.moe_kernel.fused_experts
        experts.problem = self.problem
        experts.prepared = prepared
        logger.info_once(
            "Qwen3.5 channel FP8 bound canonical CT tensors to AITER (TP%d, E%d, H%d, I%d, %s, %s)",
            self.moe.moe_parallel_config.tp_size, self.problem.experts,
            self.problem.k, self.problem.n1 // 2,
            config.provenance, config.vendor_config.solution_type,
        )
