# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared admission for vision paths that skip the rotary module call."""

import inspect
import sys
from importlib import import_module

import torch

from ._common import _changed_method, declared_forward, has_vision_call_override


def _declared_helper(module, fn, name):
    return (inspect.isfunction(fn) and not hasattr(fn, "__wrapped__")
            and not fn.__closure__ and fn.__globals__ is vars(module)
            and fn.__qualname__ == fn.__code__.co_name == name)


def _native_kernel(module, kernel):
    try:
        from triton.runtime.jit import JITFunction
    except (ImportError, OSError):
        return False

    return (type(kernel) is JITFunction
            and _declared_helper(module, getattr(kernel, "fn", None), "rotary_kernel"))


def _native_rotary():
    from vllm_hcu.platforms import envs as henvs

    if not henvs.optional_custom_op_enabled():
        return None

    # The instance may have cached the same decorator as the module. Check
    # the actual definition before either fusion can skip the helper.
    try:
        module = import_module("flash_attn.ops.triton.rotary")
    except (ImportError, OSError):
        return None
    helper = getattr(module, "apply_rotary", None)
    kernel = getattr(module, "rotary_kernel", None)
    if not _declared_helper(module, helper, "apply_rotary") or not _native_kernel(module, kernel):
        return None

    # Dynamo guards a JITFunction load by identity, but cannot trace "is"
    # between Triton kernels. Only fold the comparison, never the load below.
    @torch.compiler.assume_constant_result
    def kernel_matches():
        return module.__dict__.get("rotary_kernel") is kernel

    return module, helper, helper.__code__, kernel_matches


def record_rotary_dispatch(attention_cls):
    # Whichever provider installs first owns the snapshot. A second install
    # must not bless a replacement made between the two callbacks.
    if "_vllm_hcu_vision_rotary_dispatch" in vars(attention_cls):
        return
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    methods = []
    for name in ("forward_hip", "_pre_process", "_post_process"):
        fn = getattr(ApplyRotaryEmb, name, None)
        if (not inspect.isfunction(fn) or hasattr(fn, "__wrapped__")
                or fn.__qualname__ != f"{ApplyRotaryEmb.__qualname__}.{name}"
                or fn.__code__.co_name != name):
            attention_cls._vllm_hcu_vision_rotary_dispatch = None
            return
        methods.append((name, fn, fn.__code__))
    # ApplyRotaryEmb normally inherits the dispatcher from CustomOp.
    attention_cls._vllm_hcu_vision_rotary_dispatch = (
        ApplyRotaryEmb, declared_forward(CustomOp), tuple(methods), _native_rotary(),
    )


def supports_rotary_dispatch(attention):
    snapshot = getattr(type(attention), "_vllm_hcu_vision_rotary_dispatch", None)
    if snapshot is None:
        return False
    cls, forward, methods, vendor = snapshot
    rope = attention.apply_rotary_emb
    if not (
        type(rope) is cls
        and vendor is not None
        and cls.forward is forward
        and not has_vision_call_override(rope)
        and all(getattr(cls, name, None) is fn and fn.__code__ is code
                and not _changed_method(rope, name, fn) for name, fn, code in methods)
        # CustomOp caches the bound method at construction. Checking the
        # class alone misses a rebound method or one from another instance.
        and not _changed_method(rope, "_forward_method", cls.forward_hip)
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not rope._forward_hooks
        and not rope._forward_pre_hooks
        and rope.is_neox_style
        and not rope.enable_fp32_compute
        and callable(getattr(rope, "apply_rotary_emb_flash_attn", None))
    ):
        return False
    module, helper, code, kernel_matches = vendor
    return (sys.modules.get("flash_attn.ops.triton.rotary") is module
            and rope.apply_rotary_emb_flash_attn is helper and helper.__code__ is code
            and module.__dict__.get("apply_rotary") is helper
            and module.__dict__.get("rotary_kernel") is not None
            and kernel_matches())
