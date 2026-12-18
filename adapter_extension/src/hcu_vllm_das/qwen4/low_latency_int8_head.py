# SPDX-License-Identifier: Apache-2.0
"""Opt-in INT8 decode vocabulary head; preserves the BF16 embedding/fallback.

This requantizes the loaded BF16 head, changing logits precision. It is not an
exact replacement of the checkpoint's BF16 vocabulary projection.
"""

import os

import torch

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.utils.torch_utils import direct_register_custom_op

from .low_latency_int8_head_candidate import project, quantize_weight


_w4a8_m1_profile = False
_gfx936_draft_profile = False


def _decode_int8_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    quantized_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    bf16_buckets: bool = False,
    native_bf16_fallback: bool = False,
) -> torch.Tensor:
    if (
        x.ndim == 2
        and 1 <= x.shape[0] <= 4
        and x.shape[1] == 2048
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and bias is None
    ):
        if _gfx936_draft_profile:
            return project(x, quantized_weight, weight_scale, kind="packed",
                           bn=4 if x.shape[0] <= 2 else 8,
                           warps=2 if x.shape[0] <= 2 else 1)
        if x.shape[0] == 1:
            if _w4a8_m1_profile and quantized_weight.shape[1] == 248320:
                return project(x, quantized_weight, weight_scale, kind="packed", bn=8, warps=1)
            return project(x, quantized_weight, weight_scale, kind="packed", bn=4, warps=2)
        return project(x, quantized_weight, weight_scale, bn=64, bk=256, warps=4, stages=2)
    if bf16_buckets:
        from .low_latency_gfx936_head import bf16_head
        return bf16_head(x, weight, bias,
                         fallback_decode=not native_bf16_fallback)
    if native_bf16_fallback:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
        return (rocm_unquantized_gemm_impl(x, weight, bias) if x.is_cuda
                else torch.nn.functional.linear(x, weight, bias))
    from .low_latency import decode_lm_head

    return decode_lm_head(x, weight, bias)


def _fake(x, weight, quantized_weight, weight_scale, bias=None,
          bf16_buckets=False, native_bf16_fallback=False):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    "hcu_qwen4_decode_int8_head", _decode_int8_head, fake_impl=_fake
)


def prepare_loaded_head(layer):
    """Quantize a final loaded weight without rerunning another method's loader."""
    global _gfx936_draft_profile
    weight = layer.weight
    arch = (torch.cuda.get_device_properties(weight.device).gcnArchName.split(":", 1)[0]
            if weight.is_cuda else None)
    private936 = (arch == "gfx936"
                  and os.getenv("HCU_QWEN4_GFX936_DRAFT_INT8_HEAD", "0") == "1"
                  and os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") == "draft"
                  and getattr(layer, "_hcu_private_gfx936_draft", False))
    if not (
        weight.shape == (248320, 2048)
        and weight.dtype == torch.bfloat16
        and weight.is_cuda
        and (arch == "gfx938" or private936)
    ):
        raise ValueError("INT8 head requires gfx938 or admitted private gfx936 draft BF16 vocabulary weights")
    if private936:
        _gfx936_draft_profile = True
    q, s = quantize_weight(weight.contiguous())
    layer.register_buffer("_hcu_head_int8_weight", q, persistent=False)
    layer.register_buffer("_hcu_head_int8_scale", s, persistent=False)


class _Int8HeadMixin:
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        # Post-load only; keep the original embedding and BF16 fallback weight.
        prepare_loaded_head(layer)

    def apply(self, layer, x, bias=None):
        return torch.ops.vllm.hcu_qwen4_decode_int8_head(
            x, layer.weight, layer._hcu_head_int8_weight, layer._hcu_head_int8_scale, bias,
            bool(getattr(layer, "_hcu_head_fallback_buckets", False)),
            bool(getattr(layer, "_hcu_head_fallback_native", False))
        )


class Int8DecodeLMHeadMethod(_Int8HeadMixin, UnquantizedEmbeddingMethod):
    pass


class Int8DecodeLinearLMHeadMethod(_Int8HeadMixin, UnquantizedLinearMethod):
    pass


def enable_int8_head(module):
    if os.getenv("HCU_QWEN4_INT8_LM_HEAD", "0") != "1":
        return False
    from vllm.config import get_current_vllm_config_or_none
    from vllm.logger import init_logger
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from .low_latency import DecodeLMHeadMethod, DecodeLinearLMHeadMethod

    config = get_current_vllm_config_or_none()
    if not isinstance(getattr(config, "quant_config", None), SlimQuantConfig):
        return False
    parallel = config.parallel_config
    if any(
        getattr(parallel, field) != 1
        for field in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")
    ):
        return False
    head = getattr(module, "lm_head", None)
    methods = {
        UnquantizedEmbeddingMethod: Int8DecodeLMHeadMethod,
        DecodeLMHeadMethod: Int8DecodeLMHeadMethod,
        UnquantizedLinearMethod: Int8DecodeLinearLMHeadMethod,
        DecodeLinearLMHeadMethod: Int8DecodeLinearLMHeadMethod,
    }
    if (
        head is None
        or type(getattr(head, "quant_method", None)) not in methods
        or head.weight.shape != (248320, 2048)
        or head.weight.dtype != torch.bfloat16
        or not head.weight.is_cuda
        or torch.cuda.get_device_properties(head.weight.device).gcnArchName.split(":", 1)[0]
        != "gfx938"
    ):
        return False
    head.quant_method = methods[type(head.quant_method)]()
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in INT8 decode LM head; BF16 checkpoint head will be "
        "requantized after loading (changes logits precision)"
    )
    return True
