# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Expose official QuantizedActivation input keys on Core Triton FP8/INT8 linears.

Core 0.36's ``Fp8LinearKernel.apply_weights`` already consumes pre-quantized
``QuantizedActivation`` inputs whenever ``input_quant_key()`` returns a
``QuantKey``, and ``CutlassInt8LinearKernel`` implements the matching INT8
path. On HCU, Core selects ``TritonFp8LinearKernel`` and
``TritonInt8LinearKernel`` (accelerated by Adapter's ``vllm_scaled_mm``
bridge); exposing their exact per-token/static keys lets upstream and HCU
fused producers (gated attention output, GDN gated RMSNorm, etc.) pass
pre-quantized activations directly into ``o_proj`` / ``out_proj`` without
re-quantizing.
"""

from __future__ import annotations

from functools import wraps
import logging

import torch
from vllm import envs

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_vllm_das.quantization.triton_quant_activation")

_INT8_APPLY_BINDING: tuple[type, object, object] | None = None


def native_int8_apply_binding(cls: type):
    """Return the original TritonInt8LinearKernel.apply_weights when wrapped by us."""
    binding = _INT8_APPLY_BINDING
    if (
        binding is not None
        and binding[0] is cls
        and getattr(cls, "apply_weights", None) is binding[1]
    ):
        return binding[2]
    return getattr(cls, "apply_weights", None)


def _op_disabled() -> bool:
    try:
        return bool(
            adapter_module("kill_switch").op_disabled("vllm_triton_quant_activation")
        )
    except Exception:
        return False


def install() -> bool:
    """Enable official QuantizedActivation consumption on Triton FP8 & INT8 linear kernels."""
    try:
        from vllm.model_executor.kernels.linear.fp8.triton import TritonFp8LinearKernel
        from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            as_quantized_activation,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticTensorSym,
            kInt8DynamicTokenSym,
        )
    except Exception:
        return False

    if not getattr(TritonFp8LinearKernel.input_quant_key, "_hcu_quant_activation", False):
        orig_fp8_key = TritonFp8LinearKernel.input_quant_key

        @wraps(orig_fp8_key)
        def fp8_input_quant_key(self):
            if (
                not optional_custom_ops_allowed()
                or envs.VLLM_BATCH_INVARIANT
                or _op_disabled()
                or getattr(self, "fp8_dtype", None) != torch.float8_e4m3fn
                or self.get_output_padding() is not None
            ):
                return orig_fp8_key(self)
            key = self.config.activation_quant_key
            if key in (kFp8StaticTensorSym, kFp8DynamicTokenSym):
                return key
            return orig_fp8_key(self)

        fp8_input_quant_key._hcu_quant_activation = True
        TritonFp8LinearKernel.input_quant_key = fp8_input_quant_key

    if not getattr(TritonInt8LinearKernel.input_quant_key, "_hcu_quant_activation", False):
        orig_int8_key = TritonInt8LinearKernel.input_quant_key
        orig_int8_apply = TritonInt8LinearKernel.apply_weights

        @wraps(orig_int8_key)
        def int8_input_quant_key(self):
            if (
                not optional_custom_ops_allowed()
                or envs.VLLM_BATCH_INVARIANT
                or _op_disabled()
            ):
                return orig_int8_key(self)
            cfg = getattr(self, "config", None)
            if (
                cfg is not None
                and not getattr(cfg, "is_static_input_scheme", True)
                and getattr(cfg, "input_symmetric", False)
            ):
                return kInt8DynamicTokenSym
            return orig_int8_key(self)

        @wraps(orig_int8_apply)
        def int8_apply_weights(self, layer, x, bias=None):
            if not isinstance(x, QuantizedActivation):
                return orig_int8_apply(self, layer, x, bias=bias)
            qa = as_quantized_activation(x, self.input_quant_key())
            if qa is None:
                return orig_int8_apply(self, layer, x, bias=bias)
            w_q, w_s, _i_s, _i_zp, azp_adj = self._get_layer_params(layer)
            x_2d = qa.data.view(-1, qa.data.shape[-1])
            scale_2d = qa.scale.view(-1, qa.scale.shape[-1]) if qa.scale.ndim > 2 else qa.scale
            out = torch.ops.vllm.int8_scaled_mm_func(
                x_2d, w_q, scale_2d, w_s, qa.orig_dtype, bias, azp_adj, None
            )
            output_shape = [*qa.orig_shape[:-1], w_q.shape[1]]
            return out.view(*output_shape)

        int8_input_quant_key._hcu_quant_activation = True
        int8_apply_weights._hcu_quant_activation = True
        global _INT8_APPLY_BINDING
        _INT8_APPLY_BINDING = (TritonInt8LinearKernel, int8_apply_weights, orig_int8_apply)
        TritonInt8LinearKernel.input_quant_key = int8_input_quant_key
        TritonInt8LinearKernel.apply_weights = int8_apply_weights

    return True


__all__ = ["install", "native_int8_apply_binding"]
