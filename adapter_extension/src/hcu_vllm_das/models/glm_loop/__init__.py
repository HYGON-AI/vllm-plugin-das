# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy HCU dispatch for the GLM-5.4 backport."""

from importlib import import_module
from typing import Any

__all__ = ["GlmLoopForCausalLM", "GlmLoopMTP"]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    module = "model" if name == "GlmLoopForCausalLM" else "mtp"
    return getattr(import_module(f".hcu.{module}", __name__), name)
