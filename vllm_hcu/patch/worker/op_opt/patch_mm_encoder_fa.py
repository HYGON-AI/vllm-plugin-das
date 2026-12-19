# SPDX-License-Identifier: Apache-2.0
"""Make vision Q/K/V contiguous for HCU's unpacked FlashAttention API."""
from __future__ import annotations
import functools
import torch
import torch.nn.functional as F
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
        original_head_dim = q.shape[-1]
        pad_head = (
            not is_rocm_aiter
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and original_head_dim == k.shape[-1] == v.shape[-1] == 72
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0]
            == "gfx946"
        )
        if pad_head:
            # The gfx946 BF16 hdim72 persistent kernel faults at length 784.
            # Zero padding selects hdim128 while retaining the original logits.
            if scale is None:
                scale = original_head_dim ** -0.5
            q, k, v = (F.pad(tensor, (0, 128 - original_head_dim)) for tensor in (q, k, v))
        elif not is_rocm_aiter:
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        output = original(
            q, k, v, batch_size, is_rocm_aiter, fa_version,
            scale, cu_seqlens, max_seqlen,
        )
        return output[..., :original_head_dim].contiguous() if pad_head else output

    setattr(hcu_vit_flash_attn_wrapper, _WRAPPER, True)
    setattr(target, "_vllm_hcu_original_vit_flash_attn_wrapper", original)
    setattr(target, "vit_flash_attn_wrapper", hcu_vit_flash_attn_wrapper)
    setattr(target, _MARKER, True)
    return True

def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))

__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
