# SPDX-License-Identifier: Apache-2.0
"""Make vision Q/K/V contiguous for HCU's unpacked FlashAttention API."""
from __future__ import annotations
import functools
from types import ModuleType
from ._common import already_applied, load_exact_module, require_callable, require_exact_signature

TARGET_MODULE = "vllm.model_executor.layers.attention.mm_encoder_attention"
PATCH_ID = "worker.op_opt.attention.vit_fa_contiguous"
TARGETS = (f"{TARGET_MODULE}.vit_flash_attn_wrapper",)
_MARKER = "_vllm_hcu_vit_fa_contiguous_applied"
_WRAPPER = "_vllm_hcu_vit_fa_contiguous_wrapper"

def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if already_applied(target, _MARKER, ((target, "vit_flash_attn_wrapper", TARGETS[0], _WRAPPER),)):
        return False
    original = require_callable(target, "vit_flash_attn_wrapper", TARGETS[0])
    require_exact_signature(
        original, TARGETS[0],
        positional=("q", "k", "v", "batch_size", "is_rocm_aiter", "fa_version", "scale", "cu_seqlens", "max_seqlen"),
        defaults={"scale": None, "cu_seqlens": None, "max_seqlen": None},
    )

    @functools.wraps(original)
    def hcu_vit_flash_attn_wrapper(
        q, k, v, batch_size, is_rocm_aiter, fa_version,
        scale=None, cu_seqlens=None, max_seqlen=None,
    ):
        # QKV projections and splits can leave gaps between sequence rows.
        # The vendor unpacked varlen kernel requires fully contiguous inputs.
        if not is_rocm_aiter:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        return original(
            q, k, v, batch_size, is_rocm_aiter, fa_version,
            scale, cu_seqlens, max_seqlen,
        )

    setattr(hcu_vit_flash_attn_wrapper, _WRAPPER, True)
    setattr(target, "_vllm_hcu_original_vit_flash_attn_wrapper", original)
    setattr(target, "vit_flash_attn_wrapper", hcu_vit_flash_attn_wrapper)
    setattr(target, _MARKER, True)
    return True

def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))

__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
