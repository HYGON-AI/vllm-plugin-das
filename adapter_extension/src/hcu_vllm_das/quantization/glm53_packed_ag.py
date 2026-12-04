# SPDX-License-Identifier: Apache-2.0
"""Coalesce the four W4A8 dispatch payloads for DP8 verification graphs."""

import torch

from vllm.distributed import get_dp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    _quantize_and_setup_dispatch,
)

logger = init_logger("vllm." + __name__)


class Glm53PackedAgPrepare(MoEPrepareAndFinalizeNaiveDPEPModular):
    dispatch_type = "packed"

    def prepare(
        self, a1, topk_weights, topk_ids, num_experts, expert_map,
        apply_router_weight_on_input, quant_config, defer_input_quant=False,
    ):
        # Cover warmup as well as graph capture: V2 passes runtime mode NONE
        # to both. A single collective requires the same four rows on every
        # rank. One-query draft and uneven prefill keep the native layouts.
        if (not self.is_sequence_parallel and self._lora_context is None
                and not apply_router_weight_on_input and not defer_input_quant
                and a1.shape == (4, 4096) and a1.dtype == torch.bfloat16
                and topk_weights.shape == topk_ids.shape == (4, 8)
                and topk_weights.dtype == torch.float32 and topk_ids.dtype == torch.int32
                and quant_config.quant_dtype == torch.int8
                and quant_config.per_act_token_quant and quant_config.block_shape is None
                and is_forward_context_available()):
            context = get_forward_context()
            dp = context.dp_metadata
            if dp is not None:
                sizes = dp.get_chunk_sizes_across_dp_rank()
                if sizes is not None and tuple(sizes) == (4,) * 8:
                    quantized, _, scales = _quantize_and_setup_dispatch(a1, quant_config)
                    if scales is None or scales.dtype != torch.float32 or scales.numel() != 4:
                        raise RuntimeError("GLM-5.3 packed all-gather requires FP32 token scales")
                    if quantized.dtype != torch.int8 or quantized.shape != (4, 4096):
                        raise RuntimeError("GLM-5.3 packed all-gather requires INT8 token activations")
                    dp_group = get_dp_group()
                    if dp_group.world_size != 8:
                        raise RuntimeError("GLM-5.3 packed all-gather requires DP8")
                    x, weights, ids, scale = self._dispatch(
                        dp_group, sizes, quantized, topk_weights, topk_ids, scales,
                    )
                    logger.info_once("GLM-5.3 W4A8 %s RCCL dispatch selected for DP8 verification",
                                     self.dispatch_type)
                    return x, scale, None, ids, weights

        return super().prepare(
            a1, topk_weights, topk_ids, num_experts, expert_map,
            apply_router_weight_on_input, quant_config, defer_input_quant,
        )


    def _dispatch(self, group, sizes, quantized, weights, ids, scales):
        payload = torch.cat((
            quantized.contiguous().view(torch.int32),
            weights.contiguous().view(torch.int32),
            ids,
            scales.reshape(4, 1).contiguous().view(torch.int32),
        ), dim=1)
        gathered = group.all_gatherv(payload, dim=0, sizes=sizes)
        x, weights, ids, scale = gathered.split((1024, 8, 8, 1), dim=1)
        return (x.contiguous().view(torch.int8), weights.contiguous().view(torch.float32),
                ids.contiguous(), scale.contiguous().view(torch.float32))
