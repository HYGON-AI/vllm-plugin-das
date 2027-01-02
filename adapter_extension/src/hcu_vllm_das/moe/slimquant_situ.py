# SPDX-License-Identifier: Apache-2.0
"""Packed SiTU experts with Core routing, shared experts and reductions."""
from functools import cache
from inspect import signature
from math import isfinite

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase

from ..environment import optional_custom_ops_allowed
from ..quantization.slimquant_packed import PackedExpertWeights
from ..slimquant_routes import map_packed_ep_expert_ids, prepare_packed_provider_inputs


@cache
def _provider():
    try:
        from boltops.fused_moe import fused_experts
    except (ImportError, OSError):
        return None
    # Older packages may accept SiLU only. Never drop the activation arguments.
    try:
        api = signature(fused_experts)
        api.bind(
            None, None, None, None, None, inplace=False, activation="situ",
            is_gated=True, use_int4_w4a8=True, per_channel_quant=True,
            w1_scale=None, w2_scale=None, output_dtype=torch.bfloat16,
            activation_situ_beta=None, activation_situ_linear_beta=None,
        )
        if not {"activation_situ_beta", "activation_situ_linear_beta", "use_int4_w4a8"} <= api.parameters.keys():
            return None
    except (ValueError, TypeError):
        return None
    return fused_experts


def select_packed_situ(layer):
    """Select once, before allocating any expanded expert weights."""
    moe = layer.moe_config
    if (moe.moe_backend != "auto" or not optional_custom_ops_allowed()
            or getattr(moe.activation, "value", moe.activation) != "situ"):
        return None
    context = get_current_vllm_config_or_none()
    if context is None:
        return None
    # A rank boundary inside a byte needs unpacking before Core slices w2.
    logical = moe.intermediate_size_per_partition_unpadded
    padded = moe.intermediate_size_per_partition
    if (moe.hidden_dim != moe.hidden_dim_unpadded
            or any(type(d) is not int or d <= 0 or d % 2 for d in (moe.hidden_dim, logical, padded))
            or logical > padded):
        return None
    parallel = moe.moe_parallel_config
    offload = context.offload_config
    if (moe.in_dtype != torch.bfloat16 or not moe.is_act_and_mul
            or moe.has_bias or moe.is_lora_enabled or moe.has_hash_routing
            or layer.apply_router_weight_on_input or parallel.enable_eplb
            or moe.tp_shard_with_padding or parallel.sp_size != 1 or parallel.pcp_size != 1
            or (parallel.dp_size > 1 and not parallel.use_ag_rs_all2all_kernels)
            or (parallel.use_ep and parallel.all2all_backend != "allgather_reducescatter")
            or moe.num_local_experts < moe.experts_per_token
            or any(x is not None for x in (moe.swiglu_limit, moe.swiglu_alpha, moe.swiglu_beta))
            or offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size
            or getattr(context, "weight_transfer_config", None) is not None
            or context.load_config.load_format in ("dummy", "ipc_cache")):
        return None
    beta, linear = moe.activation_situ_beta, moe.activation_situ_linear_beta
    for value in (beta,) if linear is None else (beta, linear):
        if type(value) not in (float, int) or not isfinite(value) or value <= 0:
            raise ValueError("SlimQuant SiTU requires positive finite activation parameters")
    from hcu_adapter.bridges import vllm_model_load

    if (not callable(getattr(vllm_model_load, "validate_model_weight_update", None))
            or vllm_model_load.model_mutation_guard_unavailable_reason(context) is not None):
        return None
    provider = _provider()
    if provider is None:
        return None
    return PackedSituExperts(moe, provider)


class PackedSituExperts(FusedMoEMethodBase):
    def __init__(self, moe, provider):
        super().__init__(moe)
        self.provider = provider
        self.weights = None

    @property
    def topk_indices_dtype(self):
        return torch.int32

    def get_fused_moe_quant_config(self, layer):
        return None

    def validate_weight_update(self, layer, *, operation):
        raise RuntimeError(f"Packed SiTU experts require a new worker for {operation}")

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        if self.weights is not None or hidden_size != self.moe.hidden_dim_unpadded:
            raise ValueError("Packed SiTU requires fresh weights and an unpadded hidden dimension")
        self.weights = PackedExpertWeights(
            layer, num_experts, hidden_size, intermediate_size_per_partition,
            extra_weight_attrs["weight_loader"], extra_weight_attrs,
            tp_size=self.moe.moe_parallel_config.tp_size,
            logical=self.moe.intermediate_size_per_partition_unpadded,
        )

    def process_weights_after_loading(self, layer):
        if self.weights.state != "ready":
            self.weights.prepare_boltops()
        self.weights.bundle.validate(layer.w13_weight, layer.w2_weight,
                                     layer.w13_weight_scale, layer.w2_weight_scale)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        if self.weights is None or self.weights.state != "ready":
            raise RuntimeError("Packed SiTU expert weights are incomplete")
        pair = self.weights.bundle
        pair.validate(layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if x.shape[0] == 0:
            return torch.empty_like(x)
        if self.moe.moe_parallel_config.use_ep:
            topk_ids = map_packed_ep_expert_ids(topk_ids, layer.expert_map)
        x, scores, ids = prepare_packed_provider_inputs(x, topk_weights, topk_ids)
        return self.provider(
            x, pair.w1, pair.w2, scores, ids, inplace=False, activation="situ",
            is_gated=True, use_int4_w4a8=True, per_channel_quant=True,
            w1_scale=pair.s1.flatten(1), w2_scale=pair.s2.flatten(1), output_dtype=x.dtype,
            activation_situ_beta=self.moe.activation_situ_beta,
            activation_situ_linear_beta=self.moe.activation_situ_linear_beta,
        )
