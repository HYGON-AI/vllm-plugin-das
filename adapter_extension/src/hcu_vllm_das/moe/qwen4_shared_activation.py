# SPDX-License-Identifier: Apache-2.0
"""Keep Qwen4 BF16 shared-expert SiLU arithmetic consistent with eager."""

from functools import wraps

import torch
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.models.qwen4_exp.amd.model import Qwen4ExpSparseMoeBlock


class HcuQwen4SharedSiluAndMul(SiluAndMul):
    @classmethod
    def enabled(cls):
        # Core otherwise compiles forward_native independently inside the
        # opaque MoE. That compilation can remove its intermediate BF16 round,
        # even when the outer model requests eager precision emulation.
        return True


def install_qwen4_shared_activation():
    original = Qwen4ExpSparseMoeBlock.__init__
    if getattr(original, "_hcu_qwen4_shared_activation", False):
        return

    @wraps(original)
    def initialize(self, vllm_config, prefix="", reduce_results=True):
        original(self, vllm_config, prefix, reduce_results)
        shared = self.shared_expert
        choices = vllm_config.compilation_config.custom_ops
        if (
            vllm_config.quant_config is None
            and vllm_config.model_config.dtype == torch.bfloat16
            and "-silu_and_mul" not in choices
            and not SiluAndMul.enabled()
            and shared is not None
            and type(shared.act_fn) is SiluAndMul
        ):
            shared.act_fn = HcuQwen4SharedSiluAndMul()

    initialize._hcu_qwen4_shared_activation = True
    Qwen4ExpSparseMoeBlock.__init__ = initialize
