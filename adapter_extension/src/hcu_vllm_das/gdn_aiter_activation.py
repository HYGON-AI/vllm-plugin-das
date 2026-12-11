# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Discover HCU AITER GDN prefill/decode backend support for vLLM 0.33."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU AITER GDN extension requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU AITER GDN extension requires the HCU platform")

    from . import gdn_aiter

    gdn_aiter.install()
    from .environment import gdn_ck_prefill_enabled

    if gdn_ck_prefill_enabled():
        from . import gdn_ck

        gdn_ck.install()


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-gdn-aiter",
        api_version=1,
        priority=56,
        capabilities=frozenset({"hcu-gdn-aiter"}),
        activate=activate,
    )
