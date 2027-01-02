# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Expose official QuantizedActivation input keys on Core Triton FP8 linears.

Core 0.36's ``Fp8LinearKernel.apply_weights`` already consumes pre-quantized
``QuantizedActivation`` inputs natively whenever ``input_quant_key()`` returns
a ``QuantKey``. On HCU, Core selects ``TritonFp8LinearKernel`` (accelerated by
Adapter's ``vllm_scaled_mm`` bridge); exposing its exact per-token/static FP8
keys lets upstream and HCU fused producers (gated attention output, GDN gated
RMSNorm, etc.) pass pre-quantized FP8 activations directly into ``o_proj`` /
``out_proj`` without re-quantizing, while leaving ``TritonInt8LinearKernel``
untouched so Adapter/Plugin INT8 native callable anchors remain intact.
"""

from __future__ import annotations

from functools import wraps
import logging

import torch
from vllm import envs

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_vllm_das.quantization.triton_quant_activation")


def _op_disabled() -> bool:
    try:
        return bool(
            adapter_module("kill_switch").op_disabled("vllm_triton_quant_activation")
        )
    except Exception:
        return False


def _quant_fp8_opted_out() -> bool:
    try:
        from vllm.model_executor.custom_op import get_cached_compilation_config

        return "-quant_fp8" in get_cached_compilation_config().custom_ops
    except Exception:
        return False


def install() -> bool:
    """Enable official QuantizedActivation consumption on Triton FP8 linear kernels."""
    try:
        from vllm.model_executor.kernels.linear.fp8.triton import TritonFp8LinearKernel
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8DynamicTokenSym,
            kFp8StaticTensorSym,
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
                or _quant_fp8_opted_out()
                or getattr(self, "fp8_dtype", None) != torch.float8_e4m3fn
                or self.get_output_padding() is not None
            ):
                return orig_fp8_key(self)
            cfg = getattr(self, "config", None)
            key = getattr(cfg, "activation_quant_key", None)
            if key in (kFp8StaticTensorSym, kFp8DynamicTokenSym):
                return key
            return orig_fp8_key(self)

        fp8_input_quant_key._hcu_quant_activation = True
        TritonFp8LinearKernel.input_quant_key = fp8_input_quant_key

    return True


__all__ = ["install"]
