# SPDX-License-Identifier: Apache-2.0
"""Fuse the MLP projection bias and outer vision residual with both BF16 rounds."""

from __future__ import annotations

import functools
import os
from types import ModuleType

import torch
from vllm.logger import init_logger

from . import patch_qwen3_vision_gelu_quant as mlp_patch
from ._common import (
    already_applied,
    has_vision_call_override,
    load_exact_module,
    passthrough_forward,
    require_class,
    require_vision_forward,
)

TARGET_MODULE = "vllm.model_executor.models.qwen3_vl"
PATCH_ID = "worker.op_opt.qwen3_vision.bias_residual"
TARGETS = (f"{TARGET_MODULE}.Qwen3_VisionBlock.forward",)
_MARKER = "_vllm_hcu_vision_bias_residual_applied"
_WRAPPER = "_vllm_hcu_vision_bias_residual_wrapper"
logger = init_logger("vllm." + __name__)


def _has_mlp_override(mlp):
    # GELU can install later. Wrappers can copy its marker, so check identity.
    cls = type(mlp)
    return (has_vision_call_override(mlp)
            or getattr(cls, "forward", None) is not getattr(cls, mlp_patch._INSTALLED_FORWARD, None))


def _supports(mlp, x):
    return (
        os.environ.get("VLLM_HCU_VISION_GELU_QUANT") == "1"
        and os.environ.get("VLLM_HCU_VISION_BIAS_GELU_QUANT") == "1"
        and os.environ.get("VLLM_HCU_VISION_FC2_PADDING", "0") == "0"
        and x.ndim == 3
        and x.shape[1:] == (1, 1152)
        and 0 < x.shape[0] <= 524280
        and x.is_contiguous()
        and not mlp._forward_hooks
        and not mlp._forward_pre_hooks
        and type(mlp.act_fn) is torch.nn.GELU
        and mlp.act_fn.approximate == "none"
        and not mlp.act_fn._forward_hooks
        and not mlp.act_fn._forward_pre_hooks
        # Reject before projecting, otherwise fallback would run FC1 twice.
        and not mlp_patch._has_activation_or_fc2_override(mlp)
        and mlp_patch._supports_bias_projection(mlp, x)
        and mlp_patch._supports_padded_fc2(
            mlp,
            require_loader_tracking=os.environ.get("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "0") == "1",
        )
        and isinstance(mlp.linear_fc2.bias, torch.Tensor)
    )


def _forward_mlp_residual(mlp, x, residual, quanted_norm=None, input_norm=None):
    if input_norm is not None:
        x, quanted_norm = _norm_with_quants(input_norm, x, mlp.linear_fc1)
    # A custom norm can rebind forward even without registered hooks.
    if _has_mlp_override(mlp) or not _supports(mlp, x):
        return residual + mlp(x)
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8
    from vllm_hcu.ops.vision_bias_residual import vision_bias_residual

    if quanted_norm is None:
        projected = mlp.linear_fc1.quant_method.apply(mlp.linear_fc1, x, bias=None)
    else:
        projected = mlp.linear_fc1.quant_method.apply(
            mlp.linear_fc1, x, bias=None, x_and_scale_quanted=quanted_norm)
    if not mlp_patch._supports_fusion(mlp, projected):
        # FC1 has already run without its bias. Finish the ordinary MLP
        # instead of executing the projection a second time.
        return residual + mlp.linear_fc2(mlp.act_fn(projected + mlp.linear_fc1.bias))
    if quanted_norm is not None:
        del quanted_norm
        if input_norm is not None:
            del x
    if os.environ.get("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "0") == "1":
        from vllm_hcu.ops.gelu_quant import gelu_quant_int8_padded
        from vllm_hcu.ops.vision_padded_linear import vision_padded_linear

        quanted = gelu_quant_int8_padded(projected, mlp.linear_fc1.bias)
        # The padded API consumes only INT8/scale; no BF16 shape placeholder.
        del projected
        raw = vision_padded_linear(
            *quanted, mlp.linear_fc2.weight, mlp.linear_fc2.weight_scale, bias=None
        )
        if not torch.compiler.is_compiling():
            logger.info_once("HCU vision FC2 split padding selected")
    else:
        quanted = gelu_quant_int8(projected, mlp.linear_fc1.bias)
        raw = mlp.linear_fc2.quant_method.apply(
            mlp.linear_fc2, projected, bias=None, x_and_scale_quanted=quanted
        )
        del projected
    del quanted
    if not torch.compiler.is_compiling():
        logger.info_once("HCU vision MLP bias residual fusion selected from %s", __file__)
    return vision_bias_residual(raw, mlp.linear_fc2.bias, residual)


def _norm_with_quants(norm, x, projection):
    if os.environ.get("VLLM_HCU_VISION_NORM_QUANT", "0") == "1":
        from vllm_hcu.ops.vision_layer_norm_quant import supports, vision_layer_norm_quant
        if supports(norm, x, projection):
            output, quanted, scale = vision_layer_norm_quant(x, norm.weight, norm.bias)
            return output, (quanted, scale)
    return norm(x), None


def apply_to_module(module: ModuleType) -> bool:
    qwen = load_exact_module(TARGET_MODULE, module)
    cls = require_class(qwen, "Qwen3_VisionBlock", f"{TARGET_MODULE}.Qwen3_VisionBlock")
    mlp_cls = require_class(qwen, "Qwen3_VisionMLP", f"{TARGET_MODULE}.Qwen3_VisionMLP")
    if already_applied(cls, _MARKER, ((cls, "forward", TARGETS[0], _WRAPPER),)):
        return False
    original, is_native = require_vision_forward(cls, TARGETS[0])
    enabled = is_native and os.environ.get("VLLM_HCU_VISION_BIAS_RESIDUAL", "0") == "1"
    if enabled:
        mlp_patch._record_forwards(mlp_cls)
    attention_residual = os.environ.get("VLLM_HCU_VISION_ATTN_BIAS_RESIDUAL", "0") == "1"
    audit = os.environ.get("VLLM_HCU_VISION_BIAS_RESIDUAL_AUDIT", "0") == "1"

    @functools.wraps(original)
    def forward(
        self,
        x,
        cu_seqlens,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        max_seqlen,
        sequence_lengths,
    ):
        if (
            not enabled
            or type(self) is not cls
            or type(self.mlp) is not mlp_cls
            or _has_mlp_override(self.mlp)
            or not _supports(self.mlp, x)
        ):
            return original(
                self,
                x,
                cu_seqlens,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                max_seqlen,
                sequence_lengths,
            )
        audit_input = x if audit else None
        residual_attention = getattr(self.attn, "_vllm_hcu_vision_attention_with_residual", None)
        if (attention_residual and callable(residual_attention)
                and not self.attn._forward_hooks and not self.attn._forward_pre_hooks):
            if os.environ.get("VLLM_HCU_VISION_NORM_QUANT", "0") == "1":
                x = residual_attention(
                    x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths, residual=x, input_norm=self.norm1,
                )
            else:
                x = residual_attention(
                    self.norm1(x), cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths, residual=x,
                )
        else:
            x = x + self.attn(
                self.norm1(x),
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
        # Attention or norm hooks can replace the MLP or its forward.
        # Keep the completed attention result and let the module handle the rest.
        if (type(self.mlp) is not mlp_cls or _has_mlp_override(self.mlp)
                or getattr(self.norm2, "_forward_pre_hooks", None)
                or getattr(self.norm2, "_forward_hooks", None)):
            return x + self.mlp(self.norm2(x))
        if os.environ.get("VLLM_HCU_VISION_NORM_QUANT", "0") == "1":
            output = _forward_mlp_residual(self.mlp, x, x, input_norm=self.norm2)
        else:
            output = _forward_mlp_residual(self.mlp, self.norm2(x), x)
        if audit:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            # Vision executes eagerly and serially in this correctness-only
            # audit. Compare the full block against the original GELU layout
            # as well as the original attention output/residual path.
            layout = os.environ.get("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
            try:
                if layout == "1":
                    os.environ["VLLM_HCU_VISION_GELU_SPLIT_LAYOUT"] = "0"
                reference = original(
                    self,
                    audit_input,
                    cu_seqlens,
                    rotary_pos_emb_cos,
                    rotary_pos_emb_sin,
                    max_seqlen,
                    sequence_lengths,
                )
            finally:
                if layout == "1":
                    os.environ["VLLM_HCU_VISION_GELU_SPLIT_LAYOUT"] = layout
            with gpu_sync_allowed():
                if not torch.equal(
                    output.view(torch.int16), reference.view(torch.int16)
                ):
                    raise RuntimeError(
                        "Vision MLP bias residual changed complete block output"
                    )
            logger.info(
                "HCU vision MLP bias residual full block audit bitwise equal rows=%d",
                x.shape[0],
            )
        return output

    if not is_native:
        forward = passthrough_forward(original)
    setattr(forward, _WRAPPER, True)
    cls._vllm_hcu_original_vision_block_forward = original
    cls._vllm_hcu_vision_block_entry = forward
    cls.forward = forward
    setattr(cls, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
