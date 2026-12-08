# SPDX-License-Identifier: Apache-2.0
"""Qualified opt-in top-8 softmax router for Qwen4 SlimQuant W8A8."""

import os

import torch
import triton
import triton.language as tl

from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _qwen4_top8_sort(G, W, I, PAD, SG: tl.constexpr, RENORM: tl.constexpr, HAS_PAD: tl.constexpr):
    row = tl.program_id(0)
    expert = tl.arange(0, 256)
    logits = tl.load(G + row * SG + expert).to(tl.float32)
    prob = tl.exp(logits - tl.max(logits, 0))
    prob /= tl.sum(prob, 0)
    # Match Core's non-finite probability clamp before expert selection.
    prob = tl.where((prob >= 0.0) & (prob <= 1.0), prob, 0.0)
    # Nonnegative FP32 bit patterns have numeric order. Sort probabilities,
    # including underflow ties, with lower expert id as the tie breaker.
    keys = (prob.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (
        255 - expert
    ).to(tl.uint64)
    keys = tl.sort(keys, descending=True)
    ids = 255 - (keys & 0xFFFFFFFF).to(tl.int32)
    values = (keys >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    if RENORM:
        selected_sum = tl.sum(tl.where(expert < 8, values, 0), 0)
        values /= tl.where(selected_sum > 0.0, selected_sum, 1.0)
    if HAS_PAD:
        ids = tl.where(tl.load(PAD + row), -1, ids)
    tl.store(I + row * 8 + expert, ids, expert < 8)
    tl.store(W + row * 8 + expert, values, expert < 8)


def top8_softmax(
    logits: torch.Tensor, renormalize: bool, int64_ids: bool, padding: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.empty((logits.shape[0], 8), device=logits.device, dtype=torch.float32)
    ids = torch.empty(
        (logits.shape[0], 8),
        dtype=torch.int64 if int64_ids else torch.int32,
        device=logits.device,
    )
    if logits.shape[0] > 4:
        source_rows = torch.empty_like(ids, dtype=torch.int32)
        from vllm import _custom_ops as ops
        ops.topk_softmax(weights, ids, source_rows, logits, renormalize, is_padding=padding)
        return weights, ids
    _qwen4_top8_sort[(logits.shape[0],)](
        logits, weights, ids, padding, logits.stride(0), renormalize, padding is not None, num_warps=4
    )
    return weights, ids


def _fake(logits: torch.Tensor, renormalize: bool, int64_ids: bool, padding: torch.Tensor | None):
    return (
        torch.empty((logits.shape[0], 8), device=logits.device, dtype=torch.float32),
        torch.empty(
            (logits.shape[0], 8),
            device=logits.device,
            dtype=torch.int64 if int64_ids else torch.int32,
        ),
    )


direct_register_custom_op(
    op_name="hcu_qwen4_top8_softmax", op_func=top8_softmax, fake_impl=_fake
)


def enable_qwen4_tiny_router():
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config

    if envs.VLLM_BATCH_INVARIANT or os.getenv("HCU_QWEN4_TINY_ROUTER", '1') != "1":
        return
    context = get_current_vllm_config_or_none()
    if not isinstance(getattr(context, "quant_config", None), SlimQuantW8A8Config):
        return
    if "Qwen4ExpForConditionalGeneration" not in (getattr(context.model_config.hf_config, "architectures", None) or []):
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )
    except ImportError:
        # vLLM 0.33 keeps its padding helper in fused_topk_router.
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            _get_padding_mask as get_moe_padding_mask,
        )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter,
    )

    original = FusedTopKRouter._compute_routing
    if getattr(original, "_hcu_qwen4_tiny_router", False):
        return

    def route(self, hidden_states, router_logits, indices_type, *, input_ids=None):
        padding = get_moe_padding_mask(router_logits.shape[0])
        # Keep native padding and EPLB behavior, including graph/DP pad ids.
        if (
            self.top_k == 8
            and self.global_num_experts == 256
            and self.scoring_func == "softmax"
            and self.eplb_state is None
            and router_logits.is_cuda
            and router_logits.ndim == 2
            and router_logits.shape[1] == 256
            and router_logits.dtype == torch.bfloat16
            and router_logits.is_contiguous()
            and indices_type in (None, torch.int32, torch.int64)
            and (padding is None or (padding.device == router_logits.device and padding.dtype == torch.bool and padding.is_contiguous()))
        ):
            return torch.ops.vllm.hcu_qwen4_top8_softmax(
                router_logits, self.renormalize, indices_type == torch.int64, padding
            )
        return original(
            self, hidden_states, router_logits, indices_type, input_ids=input_ids
        )

    route._hcu_qwen4_tiny_router = True
    FusedTopKRouter._compute_routing = route
    from vllm.logger import init_logger

    init_logger("vllm.hcu_qwen4").info("Enabled experimental Qwen4 top-8 router")
