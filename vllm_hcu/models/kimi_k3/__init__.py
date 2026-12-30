# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 model — hardware-isolated entry point.

This module lazily exports the HCU model classes used by the model registry.
"""

from typing import TYPE_CHECKING

# The plugin owns the HCU implementation.  Keep imports lazy so plugin
# discovery on CPU and non-ROCm hosts can still inspect the registry without
# importing accelerator-only kernels.
if TYPE_CHECKING:
    from .backend.linear import KimiLinearForCausalLM
    from .backend.model import KimiK3ForConditionalGeneration
    from .backend.mtp import KimiK3MTP


def __getattr__(name: str):
    if name == "KimiK3ForConditionalGeneration":
        from .backend.model import KimiK3ForConditionalGeneration

        return KimiK3ForConditionalGeneration
    if name == "KimiK3MTP":
        from .backend.mtp import KimiK3MTP

        return KimiK3MTP
    if name == "KimiLinearForCausalLM":
        from .backend.linear import KimiLinearForCausalLM

        return KimiLinearForCausalLM
    raise AttributeError(name)

__all__ = [
    "KimiK3ForConditionalGeneration",
    "KimiK3MTP",
    "KimiLinearForCausalLM",
]
