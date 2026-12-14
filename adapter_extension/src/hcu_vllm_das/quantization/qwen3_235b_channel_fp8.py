# SPDX-License-Identifier: Apache-2.0
"""Bind Qwen3 235B TP4 channel-FP8 IPC weights to native AITER."""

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
PROBLEM = aiter_fp8.Problem(
    tokens=1,
    experts=128,
    n1=768,
    n2=4096,
    k=4096,
    topk=8,
    dtype=torch.bfloat16,
    architecture="gfx938",
)


def _is_gfx938():
    return (
        current_platform.device_name == "hcu"
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(torch.cuda.current_device())
        .gcnArchName.split(":")[0] == PROBLEM.architecture
    )


def resolve_aiter_config(tokens):
    config = aiter_fp8.get_config(
        replace(PROBLEM, tokens=tokens), use_shuffle=False, solution_type=None
    )
    if config.vendor_config.need_shuffle or config.vendor_config.need_shuffle_scale:
        raise ValueError("Qwen3 235B TP4 AITER requires canonical expert tensors")
    return config


class Qwen3235BChannelFp8Experts(AiterFp8ChannelExperts):
    _supports_current_device = staticmethod(_is_gfx938)

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        self.prepared = None
        self.configs = {}

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):
        if (
            activation != MoEActivation.SILU
            or global_num_experts != PROBLEM.experts
            or expert_map is not None
            or a1q_scale is not None
            or a2_scale is not None
            or expert_tokens_meta is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("Unsupported Qwen3 235B TP4 FP8 AITER routing or activation")
        if self.prepared is None:
            raise RuntimeError("Qwen3 235B TP4 FP8 AITER weights have not been bound")

        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        self.prepared.validate_bindings(
            (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale)
        )
        if tokens not in self.configs:
            self.configs[tokens] = resolve_aiter_config(tokens)
        aiter_fp8.run(
            hidden_states, topk_weights, topk_ids, self.prepared,
            self.configs[tokens], output=output,
        )


class Qwen3235BChannelFp8Method(CompressedTensorsW8A8Fp8MoEMethod):
    supports_pre_processed_weights = True

    def __init__(self, weight_quant, input_quant, moe):
        parallel = moe.moe_parallel_config
        if (
            moe.moe_backend != "aiter"
            or moe.in_dtype != PROBLEM.dtype
            or moe.activation != MoEActivation.SILU
            or not moe.is_act_and_mul
            or moe.has_bias
            or moe.is_lora_enabled
            or parallel.tp_size != 4
            or parallel.dp_size != 1
            or parallel.pcp_size != 1
            or parallel.sp_size != 1
            or parallel.use_ep
            or parallel.enable_eplb
            or moe.num_logical_experts != PROBLEM.experts
            or moe.experts_per_token != PROBLEM.topk
            or moe.hidden_dim != PROBLEM.k
            or moe.intermediate_size_per_partition * 2 != PROBLEM.n1
        ):
            raise ValueError("Qwen3 235B TP4 FP8 IPC requires the BW1100 AITER TP4 recipe")
        if adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe"):
            raise ValueError("Qwen3 235B TP4 FP8 AITER is disabled")

        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.weight_block_size = None
        self.block_quant = False
        self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Qwen3235BChannelFp8Experts

    def process_weights_after_loading(self, layer):
        if (
            not _is_gfx938()
            or layer.apply_router_weight_on_input
            or layer.expert_map is not None
            or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
            or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
            or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
        ):
            raise ValueError("Invalid gfx938 Qwen3 235B TP4 FP8 AITER configuration")

        config = resolve_aiter_config(1)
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
        experts.prepared = prepared
        experts.configs[1] = config
        logger.info_once(
            "Qwen3 235B TP4 channel FP8 bound canonical CT tensors to AITER (%s, %s)",
            config.provenance, config.vendor_config.solution_type,
        )
