# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Adapter extension entrypoint for Qwen4Exp long-context PCP on vLLM 0.33."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from .environment import gdn_master_enabled

    if not gdn_master_enabled():
        return

    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU Qwen4 PCP requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU Qwen4 PCP requires the HCU platform")

    from . import qwen4_pcp

    qwen4_pcp.apply_all()


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-qwen4-pcp",
        api_version=1,
        priority=59,
        capabilities=frozenset(
            {
                "qwen4-pcp",
                "qwen4-pcp-mtp",
                "qwen4-pcp-pd",
                "qwen4-pcp-gdn-prefix-scan",
            }
        ),
        activate=activate,
    )
