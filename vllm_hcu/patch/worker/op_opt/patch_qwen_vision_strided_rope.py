# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Skip only the qualified TP1 Qwen vision Q/K materialization."""

from __future__ import annotations

import functools
import os
from types import ModuleType

import torch
from vllm.logger import init_logger

from ._common import (
    already_applied,
    declared_forward,
    has_vision_call_override,
    has_vision_quant_override,
    load_exact_module,
    passthrough_forward,
    require_class,
    require_vision_forward,
)
from ._vision_rotary import record_rotary_dispatch, supports_rotary_dispatch

TARGET_MODULE = "vllm.model_executor.models.qwen2_5_vl"
PATCH_ID = "worker.op_opt.qwen_vision.strided_rope"
TARGETS = (f"{TARGET_MODULE}.Qwen2_5_VisionAttention.forward",)
_MARKER = "_vllm_hcu_vision_strided_rope_applied"
_WRAPPER = "_vllm_hcu_vision_strided_rope_wrapper"
logger = init_logger("vllm." + __name__)


def _supports(attention, x, cos, sin):
    from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear

    from vllm_hcu.platforms import envs as henvs

    qkv = attention.qkv
    if not (
        bool(henvs.VLLM_HCU_USE_CUSTOM_OPS)
        and bool(torch.version.hip)
        and attention.tp_size == 1
        and attention.num_attention_heads_per_partition == 16
        and attention.hidden_size_per_attention_head == 72
        and type(qkv) is QKVParallelLinear
        and qkv.tp_size == 1
        and type(attention.proj) is RowParallelLinear
        and attention.proj.tp_size == 1
        and not has_vision_call_override(qkv)
        and QKVParallelLinear.forward is getattr(
            type(attention), "_vllm_hcu_vision_qkv_forward", QKVParallelLinear.forward
        )
        and not qkv._forward_hooks
        and not qkv._forward_pre_hooks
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
    return supports_rotary_dispatch(attention)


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
        and not has_vision_quant_override(qkv)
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
        and not has_vision_call_override(proj)
        and RowParallelLinear.forward is getattr(
            type(attention), "_vllm_hcu_vision_proj_forward", RowParallelLinear.forward
        )
        and not proj._forward_hooks
        and not proj._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not has_vision_quant_override(proj)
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
    original, is_native = require_vision_forward(cls, TARGETS[0])
    enabled = (
        is_native
        and os.environ.get("VLLM_HCU_VISION_STRIDED_ROPE", "0").lower() in ("1", "true")
    )
    if enabled:
        from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear

        from vllm_hcu.ops.vision_strided_rotary import vision_strided_rotary

        # QKV and the output projection can share the MLP's linear forwards.
        cls._vllm_hcu_vision_qkv_forward = declared_forward(QKVParallelLinear, inherited=True)
        record_rotary_dispatch(cls)
        cls._vllm_hcu_vision_proj_forward = declared_forward(RowParallelLinear)
    bias_enabled = os.environ.get("VLLM_HCU_VISION_BIAS_ROTARY", "0").lower() in (
        "1",
        "true",
    )
    if enabled and bias_enabled:
        from vllm_hcu.ops.vision_bias_rotary import vision_bias_rotary

    def can_bypass_attention(layer):
        # The residual entry bypasses Module.__call__, including its hooks.
        # Check the class function directly, as Dynamo traces bound methods.
        return (
            is_native
            and type(layer) is cls
            and cls.forward is forward
            and not has_vision_call_override(layer)
            and not getattr(layer, "_forward_pre_hooks", None)
            and not getattr(layer, "_forward_hooks", None)
            and not torch.nn.modules.module._global_forward_pre_hooks
            and not torch.nn.modules.module._global_forward_hooks
        )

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
        if input_norm is not None:
            if can_bypass_attention(self):
                from vllm_hcu.ops.vision_layer_norm_quant import apply_or_original
                x, quanted_norm = apply_or_original(input_norm, x, getattr(self, "qkv", None))
            else:
                x = input_norm(x)
        # norm1 may have installed a hook or rebound forward on this very call.
        # A regular module call already runs its hooks, so never re-enter it.
        if residual is not None and not can_bypass_attention(self):
            return residual + self(
                x,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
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
            bias = self.qkv.bias
            if quanted_norm is None:
                projected = self.qkv.quant_method.apply(self.qkv, x, bias=None)
            else:
                projected = self.qkv.quant_method.apply(
                    self.qkv, x, bias=None, x_and_scale_quanted=quanted_norm)
        else:
            projected, _ = self.qkv(x)
        # QKV can install a rotary hook or replace the helper during this
        # call. Recheck before bypassing it and never execute QKV twice.
        fuse_rotary = (
            projected.shape == (x.shape[0], 1, 3456)
            and projected.dtype == torch.bfloat16
            and projected.device == x.device
            and projected.is_contiguous()
            and _supports(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin)
        )
        rows, batch, _ = projected.shape
        if quanted_norm is not None:
            del quanted_norm
        if owned_norm and os.environ.get("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT") != "1":
            del x
        if not fuse_rotary:
            if fused_bias:
                projected = projected + bias
                fused_bias = False
            qkv = projected.reshape(rows, batch, 3, 16, 72).transpose(0, 1)
            v = qkv[:, :, 2]
            qk = qkv[:, :, :2].permute(2, 0, 1, 3, 4).reshape(2 * batch, rows, 16, 72)
            rotated = self.apply_rotary_emb(
                qk.contiguous(), rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            del qk, qkv
        elif fused_bias:
            rotated, v = vision_bias_rotary(
                projected, bias, rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            # Both outputs own storage; no view keeps the large QKV alive.
            # Same-stream allocator reuse happens after the queued readers.
            del projected
        else:
            rotated = vision_strided_rotary(
                projected, rotary_pos_emb_cos, rotary_pos_emb_sin
            )
            v = projected.view(rows, 1, 3, 16, 72).permute(1, 0, 2, 3, 4)[:, :, 2]
        q, k = rotated.view(2, batch, rows, 16, 72).unbind(dim=0)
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
        context = context.permute(1, 0, 2, 3).reshape(rows, batch, 1152).contiguous()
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
        if fuse_rotary and not torch.compiler.is_compiling():
            logger.info_once("HCU vision strided rotary selected from %s", __file__)
        return output

    @functools.wraps(original)
    def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                max_seqlen, sequence_lengths):
        return with_residual(self, x, cu_seqlens, rotary_pos_emb_cos,
                             rotary_pos_emb_sin, max_seqlen, sequence_lengths)

    if not is_native:
        forward = passthrough_forward(original)
    cls._vllm_hcu_vision_attention_with_residual = with_residual
    setattr(forward, _WRAPPER, True)
    cls._vllm_hcu_original_vision_strided_rope_forward = original
    cls.forward = forward
    setattr(cls, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
