# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Skip only the qualified TP1 Qwen vision Q/K materialization."""

from __future__ import annotations

import functools
import inspect
import os
from types import MethodType, ModuleType

import torch
from vllm.logger import init_logger

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.models.qwen2_5_vl"
PATCH_ID = "worker.op_opt.qwen_vision.strided_rope"
TARGETS = (f"{TARGET_MODULE}.Qwen2_5_VisionAttention.forward",)
_MARKER = "_vllm_hcu_vision_strided_rope_applied"
_WRAPPER = "_vllm_hcu_vision_strided_rope_wrapper"
logger = init_logger("vllm." + __name__)


def _supports(attention, x, cos, sin):
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from vllm_hcu.platforms import envs as henvs

    rope = attention.apply_rotary_emb
    qkv = attention.qkv
    if not (
        bool(henvs.VLLM_HCU_USE_CUSTOM_OPS)
        and bool(torch.version.hip)
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and attention.tp_size == 1
        and attention.num_attention_heads_per_partition == 16
        and attention.hidden_size_per_attention_head == 72
        and type(qkv) is QKVParallelLinear
        and qkv.tp_size == 1
        and type(attention.proj) is RowParallelLinear
        and attention.proj.tp_size == 1
        and "forward" not in qkv.__dict__
        and QKVParallelLinear.forward is getattr(
            type(attention), "_vllm_hcu_vision_qkv_forward", QKVParallelLinear.forward
        )
        and not qkv._forward_hooks
        and not qkv._forward_pre_hooks
        and type(rope) is ApplyRotaryEmb
        and "forward" not in rope.__dict__
        and ApplyRotaryEmb.forward is getattr(
            type(attention), "_vllm_hcu_vision_rope_forward", ApplyRotaryEmb.forward
        )
        # Dynamo can trace direct method access but may take getattr's default.
        and isinstance(getattr(rope, "_forward_method", None), MethodType)
        and rope._forward_method.__func__ is ApplyRotaryEmb.forward_hip
        and rope.is_neox_style
        and not rope.enable_fp32_compute
        and callable(getattr(rope, "apply_rotary_emb_flash_attn", None))
        and not rope._forward_hooks
        and not rope._forward_pre_hooks
        and x.ndim == 3
        and x.shape[1:] == (1, 1152)
        and 0 < x.shape[0] <= 524280
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and isinstance(cos, torch.Tensor)
        and isinstance(sin, torch.Tensor)
        and cos.shape == sin.shape == (x.shape[0], 36)
        and cos.dtype == sin.dtype == x.dtype
        and cos.device == sin.device == x.device
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        return False
    try:
        from flash_attn.ops.triton.rotary import apply_rotary, rotary_kernel
    except ImportError:
        return False
    return rope.apply_rotary_emb_flash_attn is apply_rotary and callable(
        getattr(rotary_kernel, "__getitem__", None)
    )


def _supports_bias_projection(attention, x):
    from vllm_hcu.platforms import envs as henvs

    qkv = attention.qkv
    bias = getattr(qkv, "bias", None)
    method = getattr(qkv, "quant_method", None)
    return (
        henvs.custom_quantization_gemm_enabled()
        and (
            henvs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT
            or henvs.VLLM_HCU_USE_FUSED_RMS_QUANT
        )
        and getattr(qkv, "return_bias", False)
        and not getattr(qkv, "skip_bias_add", True)
        and not getattr(qkv, "gather_output", True)
        and type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
        and type(method).__module__
        == "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
        and isinstance(bias, torch.Tensor)
        and bias.shape == (3456,)
        and bias.dtype == torch.bfloat16
        and bias.device == x.device
        and bias.is_contiguous()
    )


def _supports_output_residual(attention, context, residual):
    from vllm.model_executor.layers.linear import RowParallelLinear

    from vllm_hcu.platforms import envs as henvs

    proj = attention.proj
    method = getattr(proj, "quant_method", None)
    bias = getattr(proj, "bias", None)
    return (
        henvs.custom_quantization_gemm_enabled()
        and type(proj) is RowParallelLinear
        and proj.tp_size == 1
        and proj.return_bias
        and not proj.skip_bias_add
        and "forward" not in proj.__dict__
        and RowParallelLinear.forward is getattr(
            type(attention), "_vllm_hcu_vision_proj_forward", RowParallelLinear.forward
        )
        and not proj._forward_hooks
        and not proj._forward_pre_hooks
        and type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
        and type(method).__module__ == "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
        and isinstance(bias, torch.Tensor)
        and bias.shape == (1152,)
        and bias.dtype == context.dtype == residual.dtype == torch.bfloat16
        and bias.device == context.device == residual.device
        and bias.is_contiguous()
        and context.is_cuda
        and context.shape == residual.shape
        and context.ndim == 3
        and context.shape[1:] == (1, 1152)
        and context.is_contiguous()
        and residual.is_contiguous()
    )


def _project_with_residual(attention, context, residual):
    if not _supports_output_residual(attention, context, residual):
        output, _ = attention.proj(context)
        return residual + output
    from vllm_hcu.ops.vision_bias_residual import vision_bias_residual

    raw = attention.proj.quant_method.apply(attention.proj, context, bias=None)
    if not torch.compiler.is_compiling():
        logger.info_once("HCU vision attention output bias residual fusion selected")
    return vision_bias_residual(raw, attention.proj.bias, residual)


def apply_to_module(module: ModuleType) -> bool:
    qwen = load_exact_module(TARGET_MODULE, module)
    cls = require_class(
        qwen, "Qwen2_5_VisionAttention", f"{TARGET_MODULE}.Qwen2_5_VisionAttention"
    )
    if already_applied(cls, _MARKER, ((cls, "forward", TARGETS[0], _WRAPPER),)):
        return False
    original = require_callable(cls, "forward", TARGETS[0])
    require_exact_signature(
        original,
        TARGETS[0],
        positional=(
            "self",
            "x",
            "cu_seqlens",
            "rotary_pos_emb_cos",
            "rotary_pos_emb_sin",
            "max_seqlen",
            "sequence_lengths",
        ),
    )
    enabled = os.environ.get("VLLM_HCU_VISION_STRIDED_ROPE", "0").lower() in (
        "1",
        "true",
    )
    if enabled:
        from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
        from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

        from vllm_hcu.ops.vision_strided_rotary import vision_strided_rotary

        # QKV and the output projection can share the MLP's linear forwards.
        cls._vllm_hcu_vision_qkv_forward = inspect.unwrap(QKVParallelLinear.forward)
        cls._vllm_hcu_vision_rope_forward = inspect.unwrap(ApplyRotaryEmb.forward)
        cls._vllm_hcu_vision_proj_forward = inspect.unwrap(RowParallelLinear.forward)
    bias_enabled = os.environ.get("VLLM_HCU_VISION_BIAS_ROTARY", "0").lower() in (
        "1",
        "true",
    )
    if enabled and bias_enabled:
        from vllm_hcu.ops.vision_bias_rotary import vision_bias_rotary

    def with_residual(
        self,
        x,
        cu_seqlens,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        max_seqlen,
        sequence_lengths,
        residual=None,
        quanted_norm=None,
        input_norm=None,
    ):
        # The block calls this helper directly. Preserve a subclass, instance
        # override or later wrapper, including one that delegates to forward.
        # Dynamo can misidentify a bound method's __func__ during tracing.
        if residual is not None and (
            type(self) is not cls
            or cls.forward is not forward
            or "forward" in self.__dict__
        ):
            return residual + self(
                input_norm(x) if input_norm is not None else x,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        if input_norm is not None:
            from vllm_hcu.ops.vision_layer_norm_quant import apply_or_original
            x, quanted_norm = apply_or_original(input_norm, x, self.qkv)
        owned_norm = input_norm is not None and quanted_norm is not None
        if (
            not enabled
            or type(self) is not cls
            or not _supports(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin)
        ):
            fallback = original(
                self,
                x,
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )
            return fallback if residual is None else residual + fallback
        fused_bias = bias_enabled and _supports_bias_projection(self, x)
        if fused_bias:
            if quanted_norm is None:
                projected = self.qkv.quant_method.apply(self.qkv, x, bias=None)
            else:
                projected = self.qkv.quant_method.apply(
                    self.qkv, x, bias=None, x_and_scale_quanted=quanted_norm)
        else:
            projected, _ = self.qkv(x)
        rows = x.shape[0]
        if not (
            projected.shape == (rows, 1, 3456)
            and projected.dtype == torch.bfloat16
            and projected.device == x.device
            and projected.is_contiguous()
        ):
            fallback = original(
                self,
                x,
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )
            return fallback if residual is None else residual + fallback
        if quanted_norm is not None:
            del quanted_norm
        if owned_norm and os.environ.get("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT") != "1":
            del x
        if fused_bias:
            rotated, v = vision_bias_rotary(
                projected, self.qkv.bias, rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            # Both outputs own storage; no view keeps the large QKV alive.
            # Same-stream allocator reuse happens after the queued readers.
            del projected
        else:
            rotated = vision_strided_rotary(
                projected, rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            v = projected.view(rows, 1, 3, 16, 72).permute(1, 0, 2, 3, 4)[:, :, 2]
        q, k = rotated.view(2, 1, rows, 16, 72).unbind(dim=0)
        context = self.attn(
            query=q,
            key=k,
            value=v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        if residual is not None:
            # Attention has queued its readers on the current stream. Release
            # their owning views before allocating projection/residual outputs.
            del q, k, v, rotated
            if not fused_bias:
                del projected
        context = context.permute(1, 0, 2, 3).reshape(rows, 1, 1152).contiguous()
        if residual is None:
            output, _ = self.proj(context)
        else:
            output = _project_with_residual(self, context, residual)
        if fused_bias:
            if not torch.compiler.is_compiling():
                logger.info_once("HCU vision bias rotary fusion selected from %s", __file__)
            if os.environ.get("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT") == "1":
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                reference = original(
                    self,
                    x,
                    cu_seqlens,
                    rotary_pos_emb_cos,
                    rotary_pos_emb_sin,
                    max_seqlen,
                    sequence_lengths,
                )
                if residual is not None:
                    reference = residual + reference
                with gpu_sync_allowed():
                    if not torch.equal(
                        output.view(torch.int16), reference.view(torch.int16)
                    ):
                        raise RuntimeError(
                            "Vision bias rotary changed complete attention output"
                        )
                logger.info(
                    "HCU vision bias rotary full attention audit bitwise equal rows=%d",
                    rows,
                )
        if not torch.compiler.is_compiling():
            logger.info_once("HCU vision strided rotary selected from %s", __file__)
        return output

    @functools.wraps(original)
    def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                max_seqlen, sequence_lengths):
        return with_residual(self, x, cu_seqlens, rotary_pos_emb_cos,
                             rotary_pos_emb_sin, max_seqlen, sequence_lengths)

    cls._vllm_hcu_vision_attention_with_residual = with_residual
    setattr(forward, _WRAPPER, True)
    cls._vllm_hcu_original_vision_strided_rope_forward = original
    cls.forward = forward
    setattr(cls, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
