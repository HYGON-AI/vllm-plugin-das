# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared admission for vision paths that skip the rotary module call."""

import inspect
from types import MethodType

import torch

from ._common import declared_forward, has_vision_call_override


def record_rotary_dispatch(attention_cls):
    # Whichever provider installs first owns the snapshot. A second install
    # must not bless a replacement made between the two callbacks.
    if "_vllm_hcu_vision_rotary_dispatch" in vars(attention_cls):
        return
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    hip = inspect.unwrap(ApplyRotaryEmb.forward_hip)
    # A plain pre-installed proxy has no __wrapped__ chain to follow.
    if getattr(hip, "__qualname__", None) != f"{ApplyRotaryEmb.__qualname__}.forward_hip":
        hip = None
    # ApplyRotaryEmb normally inherits the dispatcher from CustomOp.
    attention_cls._vllm_hcu_vision_rotary_dispatch = (
        ApplyRotaryEmb, declared_forward(CustomOp), hip,
    )


def supports_rotary_dispatch(attention):
    snapshot = getattr(type(attention), "_vllm_hcu_vision_rotary_dispatch", None)
    if snapshot is None:
        return False
    cls, forward, hip = snapshot
    rope = attention.apply_rotary_emb
    if not (
        type(rope) is cls
        and hip is not None
        and cls.forward is forward
        and cls.forward_hip is hip
        and not has_vision_call_override(rope)
        and "forward_hip" not in rope.__dict__
        # CustomOp caches the bound method at construction. Checking the
        # class alone misses a rebound method or one from another instance.
        and isinstance(getattr(rope, "_forward_method", None), MethodType)
        and rope._forward_method.__self__ is rope
        and rope._forward_method.__func__ is hip
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not rope._forward_hooks
        and not rope._forward_pre_hooks
        and rope.is_neox_style
        and not rope.enable_fp32_compute
        and callable(getattr(rope, "apply_rotary_emb_flash_attn", None))
    ):
        return False
    try:
        from flash_attn.ops.triton.rotary import apply_rotary, rotary_kernel
    except ImportError:
        return False
    return rope.apply_rotary_emb_flash_attn is apply_rotary and callable(
        getattr(rotary_kernel, "__getitem__", None)
    )
