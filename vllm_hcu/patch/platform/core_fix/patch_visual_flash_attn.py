# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Adapt Qwen3-VL's flattened visual Q/K/V to gfx946 FlashAttention."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import load_exact_module, require_callable

TARGET_MODULE = "vllm.v1.attention.backends.fa_utils"
PATCH_ID = "platform.core_fix.gfx946.visual_flash_attn"
TARGETS = (f"{TARGET_MODULE}.flash_attn_varlen_func",)
_MARKER = "_vllm_hcu_gfx946_visual_qkv"


def apply_to_module(module: ModuleType) -> bool:
    import torch
    from vllm.logger import init_logger

    module = load_exact_module(TARGET_MODULE, module)
    if not torch.version.hip:
        return False

    original = require_callable(module, "flash_attn_varlen_func", TARGETS[0])
    if getattr(original, _MARKER, False):
        return False
    logger = init_logger("vllm.hcu.visual_flash_attn")

    @functools.lru_cache(maxsize=None)
    def is_gfx946(device: torch.device) -> bool:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        return arch.split(":", 1)[0] == "gfx946"

    @functools.wraps(original)
    def flash_attn_varlen_func(q, k, v, *args, **kwargs):
        # vLLM's ViT wrapper imports this entry point after flattening batch and
        # sequence. Its AITER path imports directly from AITER instead.
        if (
            q.ndim == 3
            and q.shape[-2:] == (16, 72)
            and q.dtype == torch.bfloat16
            and q.is_cuda
            and is_gfx946(q.device)
            and not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
        ):
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            logger.info_once("gfx946 visual FlashAttention made BF16 Q/K/V contiguous")
        return original(q, k, v, *args, **kwargs)

    setattr(flash_attn_varlen_func, _MARKER, True)
    module.flash_attn_varlen_func = flash_attn_varlen_func
    return True
