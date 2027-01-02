# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep Qwen4 BF16 shared-expert SiLU arithmetic consistent with eager."""

from __future__ import annotations

from functools import wraps

import torch
from vllm.model_executor.layers.activation import SiluAndMul

from ..environment import optional_custom_ops_allowed


class HcuQwen4SharedSiluAndMul(SiluAndMul):
    @classmethod
    def enabled(cls) -> bool:
        # Core otherwise compiles forward_native independently inside the
        # opaque MoE. That compilation can remove its intermediate BF16 round,
        # even when the outer model requests eager precision emulation.
        return True


def install_qwen4_shared_activation() -> bool:
    """Align Qwen4 BF16 unquantized shared-expert SiluAndMul under master switch."""
    try:
        from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock
    except Exception:
        return False

    original = Qwen4ExpSparseMoeBlock.__init__
    if getattr(original, "_hcu_qwen4_shared_activation", False):
        return True

    @wraps(original)
    def initialize(self, vllm_config, prefix="", reduce_results=True):
        original(self, vllm_config, prefix, reduce_results)
        if not optional_custom_ops_allowed():
            return
        shared = getattr(self, "shared_expert", None)
        choices = vllm_config.compilation_config.custom_ops
        if (
            vllm_config.quant_config is None
            and vllm_config.model_config.dtype == torch.bfloat16
            and "-silu_and_mul" not in choices
            and not SiluAndMul.enabled()
            and shared is not None
            and type(getattr(shared, "act_fn", None)) is SiluAndMul
        ):
            shared.act_fn = HcuQwen4SharedSiluAndMul()

    initialize._hcu_qwen4_shared_activation = True
    Qwen4ExpSparseMoeBlock.__init__ = initialize
    return True


__all__ = ["HcuQwen4SharedSiluAndMul", "install_qwen4_shared_activation"]
