# SPDX-License-Identifier: Apache-2.0
"""Packed DeepGEMM W4A8 experts for the GLM-5.3 native IPC consumer."""

import os

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEKernel,
)

from ..moe.ct_w4a8_runtime import HcuCTContiguousExperts, get_ops, make_prepare, validate_ops
from .glm53_int8_reference import Glm53Int8ReferenceConfig
from vllm.model_executor.utils import is_weights_pre_processed

logger = init_logger("vllm." + __name__)


def pack_glm53_hipc(raw, scale, pack):
    if (raw.dtype != torch.uint8 or raw.ndim != 3 or scale.dtype != torch.float16
            or scale.shape != (*raw.shape[:2], 1) or scale.device != raw.device):
        raise ValueError("GLM-5.3 HIPC requires its native packed INT4 and FP16 channel scales")
    experts, channels, width_half = raw.shape
    if not all(raw.shape) or channels % 32:
        raise ValueError("GLM-5.3 HIPC requires nonempty expert tiles with 32 aligned channels")
    # Only the nibble order changes. The raw checkpoint already stores signed
    # values, whereas CT's usual biased encoding also needs XOR 0x88.
    private = ((raw << 4) | (raw >> 4)).view(torch.int8).contiguous()
    packed = pack(private)
    if packed.data_ptr() != private.data_ptr() or packed.shape != private.shape:
        raise RuntimeError("GLM-5.3 HIPC packer changed the expected packed storage")
    padded = torch.zeros(
        scale.numel() + (2 * 1024 * 1024) // 4, dtype=torch.float32, device=scale.device,
    )
    hipc_scale = padded[:scale.numel()].view_as(scale)
    hipc_scale.copy_(scale).div_(16)
    return packed.view(experts, channels // 32, width_half * 32), hipc_scale


def reuse_glm53_hipc(weight, scale):
    if (weight.dtype != torch.uint8 or weight.ndim != 3 or not weight.is_contiguous()
            or not all(weight.shape) or weight.shape[1] % 32 or scale.dtype != torch.float32
            or scale.shape != (*weight.shape[:2], 1) or scale.device != weight.device
            or not scale.is_contiguous()
            or scale.untyped_storage().nbytes() - scale.storage_offset() * scale.element_size()
            < scale.nbytes + 2 * 1024 * 1024):
        raise ValueError("GLM-5.3 cached HIPC weight or padded scale has an invalid layout")
    experts, channels, width_half = weight.shape
    return weight.view(torch.int8).view(experts, channels // 32, width_half * 32), scale


class Glm53PackedW4A8Experts(FusedMoEMethodBase):
    supports_pre_processed_weights = True

    def __init__(self, raw, prefix):
        super().__init__(raw.moe)
        self.raw = raw
        self.ops = get_ops()
        parallel = self.moe.moe_parallel_config
        self.all2all_backend = parallel.all2all_backend
        if (self.all2all_backend not in ("allgather_reducescatter", "deepep_high_throughput")
                or not parallel.use_ep or self.moe.swiglu_limit != 10.0 or self.moe.has_bias
                or self.moe.in_dtype != torch.bfloat16):
            raise ValueError(
                f"{prefix}: GLM-5.3 packed experts require BF16 EP, AG/RS or DeepEP HT, and SiLU clamp 10"
            )
        validate_ops(self.ops, parallel.all2all_backend, self.moe.swiglu_limit)

    def create_weights(self, layer, *args, **kwargs):
        self.raw.create_weights(layer, *args, **kwargs)

    def get_fused_moe_quant_config(self, layer):
        return self.moe_quant_config

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        if self.moe_kernel is not None:
            return
        if not is_weights_pre_processed():
            raise RuntimeError("GLM-5.3 packed experts require an IPC producer")
        descriptor = FusedMoEQuantConfig.make(
            torch.int8, per_act_token_quant=True, weight_dtype="int4",
        )
        routing = layer._expert_routing_tables()
        if self.all2all_backend == "deepep_high_throughput":
            prepare = make_prepare(self.moe, descriptor, routing, get_current_vllm_config())
        else:
            prepare = maybe_make_prepare_finalize(
                self.moe, descriptor, routing, allow_new_interface=True,
            )
            pack_mode = os.environ.get("GLM53_DP8_PACKED_AG", "0")
            if pack_mode not in ("0", "1", "2"):
                raise ValueError("GLM53_DP8_PACKED_AG must be 0, 1 or 2")
            if pack_mode != "0":
                # LoRA request state can differ by rank. Select the collective
                # from process-wide configuration before any rank dispatches.
                if get_current_vllm_config().lora_config is not None:
                    raise ValueError("GLM-5.3 packed all-gather does not support LoRA")
                from .glm53_packed_ag import (
                    Glm53PackedAgPrepare,
                    MoEPrepareAndFinalizeNaiveDPEPModular,
                )

                parallel = self.moe.moe_parallel_config
                if (type(prepare) is not MoEPrepareAndFinalizeNaiveDPEPModular
                        or parallel.dp_size != 8 or prepare.is_sequence_parallel
                        or prepare.num_dispatchers() != 8):
                    raise RuntimeError("GLM-5.3 packed all-gather requires native DP8 AG/RS")
                if pack_mode == "2":
                    from .glm53_packed_ag_triton import Glm53TritonPackedAgPrepare
                    prepare = Glm53TritonPackedAgPrepare(num_dispatchers=8)
                else:
                    prepare = Glm53PackedAgPrepare(num_dispatchers=8)
        if prepare is None or prepare.activation_format != FusedMoEActivationFormat.Standard:
            raise RuntimeError("GLM-5.3 HIPC requires standard expert activation preparation")

        raw_entries = [(getattr(layer, f"{name}_weight"), getattr(layer, f"{name}_weight_scale"))
                       for name in ("w13", "w2")]
        if all(scale.dtype == torch.float32 for _, scale in raw_entries):
            packed = [reuse_glm53_hipc(weight, scale) for weight, scale in raw_entries]
            logger.info_once("GLM-5.3 MoE uses prepacked HIPC weights from IPC storage")
        else:
            packed = [pack_glm53_hipc(weight, scale, self.ops.pack) for weight, scale in raw_entries]
        weights, scales = map(tuple, zip(*packed))
        config = FusedMoEQuantConfig.make(
            torch.int8, per_act_token_quant=True, weight_dtype="int4",
            w1_scale=scales[0], w2_scale=scales[1], gemm1_clamp_limit=self.moe.swiglu_limit,
        )
        experts = HcuCTContiguousExperts(self.moe, config, weights, self.ops)
        self.moe_kernel = FusedMoEKernel(prepare, experts)
        self.moe_quant_config = config

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if self.moe_kernel is None:
            raise RuntimeError("GLM-5.3 packed MoE kernel has not loaded")
        return self.moe_kernel.apply(
            hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
            topk_weights=topk_weights, topk_ids=topk_ids, activation=layer.activation,
            global_num_experts=layer.global_num_experts, expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts, shared_experts_input=shared_experts_input,
        )


class Glm53PackedW4A8Config(Glm53Int8ReferenceConfig):
    target_experts = Glm53PackedW4A8Experts
