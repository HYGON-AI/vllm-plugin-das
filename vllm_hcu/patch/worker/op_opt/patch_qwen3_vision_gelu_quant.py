# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Avoid materializing the Qwen vision GELU intermediate before W8A8."""

from __future__ import annotations

import functools
import os
from types import ModuleType

import torch
from vllm.logger import init_logger

from ._common import (
    already_applied,
    declared_forward,
    has_vision_quant_override,
    load_exact_module,
    passthrough_forward,
    require_class,
    require_vision_forward,
)

TARGET_MODULE = "vllm.model_executor.models.qwen3_vl"
PATCH_ID = "worker.op_opt.qwen3_vision.gelu_quant"
TARGETS = (f"{TARGET_MODULE}.Qwen3_VisionMLP.forward",)
_MARKER = "_vllm_hcu_vision_gelu_quant_applied"
_WRAPPER = "_vllm_hcu_vision_gelu_quant_wrapper"
_INSTALLED_FORWARD = "_vllm_hcu_vision_gelu_quant_forward"
logger = init_logger("vllm." + __name__)


def _record_forwards(mlp_cls):
    # The first callback to install owns the snapshot. A second callback
    # must not adopt a wrapper added in between. Keep state local to this MLP.
    if _INSTALLED_FORWARD in vars(mlp_cls):
        return
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

    # Compare against the unwrapped functions, but never call them directly.
    # A pre-existing decorator must keep control of its module.
    setattr(mlp_cls, _INSTALLED_FORWARD, declared_forward(mlp_cls))
    mlp_cls._vllm_hcu_vision_fc1_forward = declared_forward(ColumnParallelLinear)
    mlp_cls._vllm_hcu_vision_act_forward = declared_forward(torch.nn.GELU)
    mlp_cls._vllm_hcu_vision_fc2_forward = declared_forward(RowParallelLinear)


def _has_activation_or_fc2_override(mlp):
    from vllm.model_executor.layers.linear import RowParallelLinear

    # A custom FC2 callable may have no instance dictionary. In that case
    # we cannot establish that it is safe to bypass the module call.
    fc2_state = getattr(mlp.linear_fc2, "__dict__", None)
    return (
        "forward" in mlp.act_fn.__dict__
        or fc2_state is None
        or "forward" in fc2_state
        or torch.nn.GELU.forward is not getattr(
            type(mlp), "_vllm_hcu_vision_act_forward", torch.nn.GELU.forward
        )
        or RowParallelLinear.forward is not getattr(
            type(mlp), "_vllm_hcu_vision_fc2_forward", RowParallelLinear.forward
        )
    )


def _supports_fusion(mlp, x):
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )

    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.linear import RowParallelLinear

    fc2 = mlp.linear_fc2
    scheme = getattr(fc2, "scheme", None)
    scheme_supports = getattr(scheme, "supports_quanted_inputs", None)
    method_supports = getattr(
        getattr(fc2, "quant_method", None), "supports_quanted_inputs", None
    )
    return (
        henvs.custom_quantization_gemm_enabled()
        and (
            henvs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT
            or henvs.VLLM_HCU_USE_FUSED_RMS_QUANT
        )
        and type(mlp.act_fn) is torch.nn.GELU
        and mlp.act_fn.approximate == "none"
        and isinstance(scheme, CompressedTensorsW8A8Int8)
        and not scheme.is_static_input_scheme
        and scheme.input_symmetric
        and callable(scheme_supports)
        and scheme_supports()
        and type(fc2) is RowParallelLinear
        and not has_vision_quant_override(fc2)
        and not _has_activation_or_fc2_override(mlp)
        # RowParallelLinear otherwise discards the pair and consumes the
        # pre-GELU projection, which may also be missing its deferred bias.
        and callable(method_supports)
        and method_supports()
        and not fc2._forward_hooks
        and not fc2._forward_pre_hooks
        and not mlp.act_fn._forward_hooks
        and not mlp.act_fn._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and getattr(fc2, "tp_size", None) == 1
        and callable(getattr(fc2, "_forward_with_hcu_quanted", None))
        and x.ndim in (2, 3)
        and x.shape[-1] == 4304
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
    )


def _supports_bias_projection(mlp, x):
    from vllm_hcu.platforms import envs as henvs

    if not henvs.custom_quantization_gemm_enabled() or not (
        henvs.VLLM_HCU_USE_FUSED_SILU_MUL_QUANT or henvs.VLLM_HCU_USE_FUSED_RMS_QUANT
    ):
        return False
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    fc1 = mlp.linear_fc1
    bias = getattr(fc1, "bias", None)
    method = getattr(fc1, "quant_method", None)
    return (
        type(fc1) is ColumnParallelLinear
        and "forward" not in fc1.__dict__
        and ColumnParallelLinear.forward is getattr(
            type(mlp), "_vllm_hcu_vision_fc1_forward", ColumnParallelLinear.forward
        )
        and getattr(fc1, "tp_size", None) == 1
        and not getattr(fc1, "return_bias", True)
        and not getattr(fc1, "skip_bias_add", True)
        and not has_vision_quant_override(fc1)
        and type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
        and type(method).__module__
        == "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
        and isinstance(bias, torch.Tensor)
        and bias.shape == (4304,)
        and bias.dtype == torch.bfloat16
        and bias.device == x.device
        and bias.is_contiguous()
        and x.ndim in (2, 3)
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and not fc1._forward_hooks
        and not fc1._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
    )


def _supports_padded_fc2(mlp, *, require_loader_tracking=True):
    """Native FC2 operands; only cached padding requires a tracked loader."""
    from vllm_hcu.ops.vision_padded_linear import loader_tracked
    fc2 = mlp.linear_fc2
    # Both padding routes would allocate a persistent copy outside the
    # worker's weights pool. Unpadded residual fusion needs no such copy.
    if require_loader_tracking and getattr(fc2, "_hcu_vision_sleep_mode", False):
        return False
    method = getattr(fc2, "quant_method", None)
    weight = getattr(fc2, "weight", None)
    scale = getattr(fc2, "weight_scale", None)
    bias = getattr(fc2, "bias", None)
    return (
        not getattr(fc2, "return_bias", True)
        and not getattr(fc2, "skip_bias_add", True)
        and not has_vision_quant_override(fc2)
        and getattr(fc2, "params_dtype", None) == torch.bfloat16
        and type(method).__name__ == "SlimQuantW4A8Int8LinearMethod"
        and type(method).__module__
        == "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
        and isinstance(weight, torch.Tensor)
        and weight.shape == (1152, 4304)
        and weight.dtype == torch.int8
        and weight.is_cuda
        and weight.is_contiguous()
        and (not require_loader_tracking or loader_tracked(weight))
        and isinstance(scale, torch.Tensor)
        and scale.numel() == 1152
        and scale.dtype == torch.float32
        and scale.device == weight.device
        and scale.is_contiguous()
        and (
            bias is None
            or (
                bias.shape == (1152,)
                and bias.dtype == torch.bfloat16
                and bias.device == weight.device
                and bias.is_contiguous()
            )
        )
        and getattr(fc2, "input_zero_point", None) is None
        and getattr(fc2, "azp_adj", None) is None
        and not fc2._forward_hooks
        and not fc2._forward_pre_hooks
    )


def apply_to_module(module: ModuleType) -> bool:
    qwen = load_exact_module(TARGET_MODULE, module)
    cls = require_class(qwen, "Qwen3_VisionMLP", f"{TARGET_MODULE}.Qwen3_VisionMLP")
    if already_applied(cls, _MARKER, ((cls, "forward", TARGETS[0], _WRAPPER),)):
        return False
    original, is_native = require_vision_forward(cls, TARGETS[0], positional=("self", "x"))
    enabled = os.environ.get("VLLM_HCU_VISION_GELU_QUANT", "0").lower() in ("1", "true")
    bias_enabled = os.environ.get("VLLM_HCU_VISION_BIAS_GELU_QUANT", "0").lower() in (
        "1",
        "true",
    )
    if enabled:
        _record_forwards(cls)
        enabled = is_native and original is getattr(cls, _INSTALLED_FORWARD)
    if enabled:
        from vllm_hcu.ops.gelu_quant import gelu_quant_int8
    padded_enabled = os.environ.get("VLLM_HCU_VISION_FC2_PADDING", "0").lower() in (
        "1",
        "true",
    )
    if enabled and padded_enabled:
        from vllm_hcu.ops.gelu_quant import gelu_quant_int8_padded
        from vllm_hcu.ops.vision_padded_linear import vision_padded_linear

    @functools.wraps(original)
    def forward(self, x):
        # Core resolves fc2(activation(fc1(x))) from the outside in.
        # An FC1 hook may replace either module for subsequent calls.
        fc2, activation = self.linear_fc2, self.act_fn
        bias = None
        if bias_enabled and _supports_bias_projection(self, x):
            # Same TP1 SlimQuant method/weight/scale; defer only its bias add.
            bias = self.linear_fc1.bias
            projected = self.linear_fc1.quant_method.apply(
                self.linear_fc1, x, bias=None
            )
        else:
            projected = self.linear_fc1(x)
        if (activation is not self.act_fn or fc2 is not self.linear_fc2
                or not _supports_fusion(self, projected)):
            if bias is not None:
                projected = projected + bias
            return fc2(activation(projected))
        # The reference activation supplies only shape/dtype to the INT8 GEMM;
        # its values are replaced by the explicitly supplied (q, scale) pair.
        if padded_enabled and _supports_padded_fc2(self):
            q, scale = gelu_quant_int8_padded(projected, bias)
            output = vision_padded_linear(
                q, scale, fc2.weight, fc2.weight_scale, fc2.bias
            )
            if not torch.compiler.is_compiling():
                logger.info_once("HCU vision FC2 K4352 padding selected from %s", __file__)
            if os.environ.get("VLLM_HCU_VISION_FC2_PADDING_AUDIT") == "1":
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                reference = fc2._forward_with_hcu_quanted(
                    projected, gelu_quant_int8(projected, bias)
                )
                with gpu_sync_allowed():
                    if not (
                        output.dtype == reference.dtype == torch.bfloat16
                        and torch.equal(
                            output.view(torch.int16), reference.view(torch.int16)
                        )
                    ):
                        raise RuntimeError(
                            "Vision FC2 padding changed the native BF16 output"
                        )
                logger.info(
                    "HCU vision FC2 padded audit bitwise equal rows=%d",
                    projected.numel() // 4304,
                )
            return output
        quanted = (
            gelu_quant_int8(projected, bias)
            if bias is not None
            else gelu_quant_int8(projected)
        )
        if not torch.compiler.is_compiling():
            if bias is not None:
                logger.info_once(
                    "HCU Qwen vision bias+GELU+INT8 fusion selected from %s", __file__
                )
            logger.info_once("HCU Qwen vision GELU+INT8 fusion selected from %s", __file__)
        return fc2._forward_with_hcu_quanted(projected, quanted)

    # A pre-hook can supply arguments accepted only by a prior decorator.
    if not enabled:
        forward = passthrough_forward(original)
    setattr(forward, _WRAPPER, True)
    setattr(cls, "_vllm_hcu_original_vision_mlp_forward", original)
    # The packaged vision provider must recognize this exact entry even
    # when GELU is disabled and the wrapper simply delegates.
    cls._vllm_hcu_vision_gelu_entry = forward
    if enabled:
        setattr(cls, _INSTALLED_FORWARD, forward)
    setattr(cls, "forward", forward)
    setattr(cls, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
