# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Select the HCU backend for unquantized linear GEMMs."""

from __future__ import annotations

import functools
from types import ModuleType

from vllm.logger import init_logger

from vllm_hcu.patch.config import BOLT_GEEM, get_hcu_config

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.layers.utils"
PATCH_ID = "worker.op_opt.gemm.default_unquantized_on_hcu"
TARGETS = (f"{TARGET_MODULE}.dispatch_unquantized_gemm",)
_MODULE_MARKER = "_vllm_hcu_default_gemm_dispatch_applied"
_WRAPPER_MARKER = "_vllm_hcu_default_gemm_dispatch_wrapper"
logger = init_logger("vllm.hcu.gemm")


def _bolt_gemm(layer, x, weight, bias=None):
    import torch
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    if (
        x.ndim == 0
        or weight.ndim != 2
        or not x.is_cuda
        or x.dtype not in (torch.float16, torch.bfloat16)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or x.shape[-1] != weight.shape[-1]
        or x.numel() == 0
        or weight.numel() == 0
        or (
            bias is not None
            and (
                bias.shape != (weight.shape[0],)
                or bias.dtype != x.dtype
                or bias.device != x.device
                or bias.stride(0) != 1
            )
        )
    ):
        return default_unquantized_gemm(layer, x, weight, bias)

    x_2d = x.reshape(-1, x.shape[-1])
    if any(stride <= 0 for tensor in (x_2d, weight) for stride in tensor.stride()):
        return default_unquantized_gemm(layer, x, weight, bias)

    from boltops.gemm import gemm_a16w16

    output = gemm_a16w16(x_2d, weight, bias=bias, dtype=None)
    logger.info_once("Using BoltOps gemm_a16w16 for unquantized linear layers")
    return output.reshape((*x.shape[:-1], weight.shape[0]))


def select_bolt_gemm(platform):
    if not platform.is_rocm():
        return None

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return _bolt_gemm if get_hcu_config(config).gemm_backend == BOLT_GEEM else None


def apply_to_module(module: ModuleType) -> bool:
    layer_utils = load_exact_module(TARGET_MODULE, module)
    if already_applied(
        layer_utils,
        _MODULE_MARKER,
        ((layer_utils, "dispatch_unquantized_gemm", TARGETS[0], _WRAPPER_MARKER),),
    ):
        return False

    original = require_callable(layer_utils, "dispatch_unquantized_gemm", TARGETS[0])
    require_exact_signature(
        original,
        TARGETS[0],
        positional=("linear_backend",),
        defaults={"linear_backend": "auto"},
    )
    default_gemm = require_callable(
        layer_utils,
        "default_unquantized_gemm",
        f"{TARGET_MODULE}.default_unquantized_gemm",
    )

    @functools.wraps(original)
    def hcu_dispatch_unquantized_gemm(linear_backend="auto"):
        if layer_utils.current_platform.is_rocm():
            return select_bolt_gemm(layer_utils.current_platform) or default_gemm
        return original(linear_backend)

    setattr(hcu_dispatch_unquantized_gemm, _WRAPPER_MARKER, True)
    setattr(layer_utils, "_vllm_hcu_original_dispatch_unquantized_gemm", original)
    setattr(layer_utils, "dispatch_unquantized_gemm", hcu_dispatch_unquantized_gemm)
    setattr(layer_utils, _MODULE_MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply",
    "apply_to_module",
    "select_bolt_gemm",
]
