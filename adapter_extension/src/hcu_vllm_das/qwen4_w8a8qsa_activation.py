# SPDX-License-Identifier: Apache-2.0
"""Opt-in W8A8 FP8 QSA provider for Qwen4 W4A8 on gfx936.

When ``VLLM_HCU_QWEN4_W8A8_QSA=1`` this activation installs the W8A8
FlashAttention FP8 QSA provider (e5m2 main KV, vendor selector, fused
prepare) and the model loader skips the legacy compat033 e4m3-only QSA
installation.  Defaults leave the established e4m3 path untouched.
"""
from __future__ import annotations

import os

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    if os.environ.get("VLLM_HCU_QWEN4_W8A8_QSA", "1") != "1":
        return
    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("W8A8 QSA provider requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("W8A8 QSA provider requires the HCU platform")

    from .attention.qwen4_qsa import install

    install()
    try:
        from .attention.qwen4_qsa_bf16 import install as install_bf16

        install_bf16()
    except Exception:
        import logging

        logging.getLogger("vllm.hcu_qwen4").exception(
            "w8a8 qsa bf16 reader install skipped")


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-qwen4-w8a8qsa",
        api_version=1,
        priority=50,
        capabilities=frozenset({"qwen4-w8a8-qsa"}),
        activate=activate,
    )
