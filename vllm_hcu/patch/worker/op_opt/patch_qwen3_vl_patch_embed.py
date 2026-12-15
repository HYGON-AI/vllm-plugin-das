# SPDX-License-Identifier: Apache-2.0
"""Honor BOLT_GEEM for Qwen3-VL's full-patch Conv3d projection."""
from __future__ import annotations

import functools
from types import ModuleType

from ..core_fix._common import (
    PatchCompatibilityError,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)
from .patch_layers_utils import _bolt_gemm_accepts, select_bolt_gemm

TARGET_MODULE = "vllm.model_executor.models.qwen3_vl"
PATCH_ID = "worker.op_opt.qwen3_vl.patch_embed_gemm"
TARGETS = (f"{TARGET_MODULE}.Qwen3_VisionPatchEmbed.forward",)
_MARKER = "_vllm_hcu_qwen3_patch_embed_gemm_applied"
_WRAPPER = "_vllm_hcu_qwen3_patch_embed_gemm_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    cls = require_class(target, "Qwen3_VisionPatchEmbed", TARGETS[0])
    original = require_callable(cls, "forward", TARGETS[0])
    if getattr(target, _MARKER, False):
        if not getattr(original, _WRAPPER, False):
            raise PatchCompatibilityError("Stale Qwen3-VL patch embedding GEMM patch")
        return False
    require_exact_signature(original, TARGETS[0], positional=("self", "x"), defaults={})

    @functools.wraps(original)
    def hcu_patch_embed_forward(self, x):
        from vllm.platforms import current_platform

        gemm = select_bolt_gemm(current_platform)
        if gemm is None:
            return original(self, x)
        # Every row already contains one complete (C, temporal, H, W) patch.
        # The original Conv3d has kernel == stride == patch size, so its
        # unfold/permute sequence preserves exactly this flattened order.
        length, _ = x.shape
        weight = self.proj.weight.view(self.hidden_size, -1)
        bias = self.proj.bias
        if not _bolt_gemm_accepts(x, weight, bias):
            return original(self, x)
        return gemm(self.proj, x, weight, bias).view(length, self.hidden_size)

    setattr(hcu_patch_embed_forward, _WRAPPER, True)
    cls.forward = hcu_patch_embed_forward
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
