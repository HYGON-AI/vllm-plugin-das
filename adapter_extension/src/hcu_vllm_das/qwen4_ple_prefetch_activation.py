# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Discover HCU Qwen4Exp AMD PLE async prefetch stream extension for vLLM 0.33."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU Qwen4Exp PLE prefetch extension requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU Qwen4Exp PLE prefetch extension requires the HCU platform")

    from . import qwen4_ple_prefetch

    qwen4_ple_prefetch.install()


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-qwen4-ple-prefetch",
        api_version=1,
        priority=58,
        capabilities=frozenset({"hcu-qwen4-ple-prefetch"}),
        activate=activate,
    )
