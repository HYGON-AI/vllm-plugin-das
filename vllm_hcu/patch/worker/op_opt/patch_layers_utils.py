# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Select the HCU backend for unquantized linear GEMMs."""

from __future__ import annotations

import functools
import sys
from types import ModuleType

# Module level, not lazy: torch.library.infer_schema evaluates the custom op's
# annotations in this module's globals when the op is registered.
import torch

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


def _bolt_gemm_accepts(x, weight, bias) -> bool:
    """Whether boltops' a16w16 GEMM covers this layer exactly as plain matmul would."""
    import torch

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
        return False
    x_2d = x.reshape(-1, x.shape[-1])
    return all(stride > 0 for tensor in (x_2d, weight) for stride in tensor.stride())


# boltops reads its tile config through plain file I/O, which Dynamo cannot trace
# inside vLLM's fullgraph compile. A registered custom op hides the call from the
# tracer: it behaves as one opaque kernel, with the fake impl giving the meta
# pass its output shape. Registration must happen outside the traced forward,
# hence the hoist into select_bolt_gemm.
_BOLT_OP_NAME = "hcu_bolt_gemm_a16w16"
_BOLT_OP_REGISTERED = False


def _bolt_gemm_op_entry(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    from boltops.gemm import gemm_a16w16

    output = gemm_a16w16(x, weight, bias=bias, dtype=None)
    logger.info_once("Using BoltOps gemm_a16w16 for unquantized linear layers")
    return output


def _bolt_gemm_op_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _ensure_bolt_op_registered() -> None:
    global _BOLT_OP_REGISTERED
    if _BOLT_OP_REGISTERED:
        return
    if not hasattr(torch.ops.vllm, _BOLT_OP_NAME):
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name=_BOLT_OP_NAME,
            op_func=_bolt_gemm_op_entry,
            mutates_args=[],
            fake_impl=_bolt_gemm_op_fake,
        )
    _BOLT_OP_REGISTERED = True


def _bolt_gemm_op(layer, x, weight, bias=None):
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    if not _bolt_gemm_accepts(x, weight, bias):
        return default_unquantized_gemm(layer, x, weight, bias)
    output = torch.ops.vllm.hcu_bolt_gemm_a16w16(
        x.reshape(-1, x.shape[-1]), weight, bias
    )
    return output.reshape((*x.shape[:-1], weight.shape[0]))


_WORKER_GEMM_BACKEND: str | None = None


def configure_gemm_backend(backend: str) -> None:
    """Keep the serialized Worker policy available outside model contexts."""
    global _WORKER_GEMM_BACKEND
    if backend not in ("AUTO", BOLT_GEEM):
        raise ValueError("gemm_backend must be AUTO or BOLT_GEEM")
    _WORKER_GEMM_BACKEND = backend


def _repair_dispatch_aliases(original, replacement) -> None:
    # These exact Core modules may import the dispatcher before Worker setup.
    # Preserve third-party replacements by updating only the original object.
    for name in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.quantization.compressed_tensors.transform.module",
    ):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "dispatch_unquantized_gemm", None) is original:
            module.dispatch_unquantized_gemm = replacement


def select_bolt_gemm(platform):
    if not platform.is_rocm():
        return None

    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    backend = (
        get_hcu_config(config).gemm_backend
        if config is not None else _WORKER_GEMM_BACKEND
    )
    if backend != BOLT_GEEM:
        return None
    _ensure_bolt_op_registered()
    return _bolt_gemm_op


def apply_to_module(module: ModuleType) -> bool:
    layer_utils = load_exact_module(TARGET_MODULE, module)
    if already_applied(
        layer_utils,
        _MODULE_MARKER,
        ((layer_utils, "dispatch_unquantized_gemm", TARGETS[0], _WRAPPER_MARKER),),
    ):
        _repair_dispatch_aliases(
            layer_utils._vllm_hcu_original_dispatch_unquantized_gemm,
            layer_utils.dispatch_unquantized_gemm,
        )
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
    _repair_dispatch_aliases(original, hcu_dispatch_unquantized_gemm)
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
