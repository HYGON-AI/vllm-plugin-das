# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Discover Mooncake PD stability & QSA layout provider without framework imports."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from .environment import _MASTER_SWITCH, _flag

    if not _flag(_MASTER_SWITCH, default=True):
        return

    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU Mooncake PD extension requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU Mooncake PD extension requires the HCU platform")

    from . import mooncake_pd, mooncake_pd_first_token

    mooncake_pd.apply()
    mooncake_pd_first_token.apply()


def extension_spec() -> ExtensionSpec:
    """Install PD first so Layer Split's health-checked frontend stays outermost."""
    return ExtensionSpec(
        name="das-hcu-mooncake-pd",
        api_version=1,
        priority=81,
        capabilities=frozenset(
            {"mooncake-pd-stability", "mooncake-qsa-layout", "mooncake-pd-first-token"}
        ),
        activate=activate,
    )
