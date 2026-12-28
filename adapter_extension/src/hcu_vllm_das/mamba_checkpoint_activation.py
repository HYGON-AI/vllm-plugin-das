# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Discover HCU Mamba/GDN/PLE prefill checkpoint providers without framework imports."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from packaging.version import Version
    from vllm.platforms import current_platform

    from .environment import gdn_ck_prefill_enabled, mamba_prefill_checkpoint_enabled

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU Mamba checkpoint extension requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU Mamba checkpoint extension requires the HCU platform")

    requested = getattr(context, "requested_capabilities", frozenset())
    checkpoint_on = mamba_prefill_checkpoint_enabled()
    if "mamba-prefill-checkpoint" in requested and not checkpoint_on:
        raise ValueError(
            "mamba-prefill-checkpoint capability requires "
            "VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1"
        )
    # Install below the checkpoint wrapper so export follows the live state update.
    from . import gdn_conv1d_prefill

    gdn_conv1d_prefill.install()
    if not checkpoint_on:
        return

    from . import (
        mamba_checkpoint_cache,
        mamba_checkpoint_step,
        mamba_prefill_checkpoint,
    )

    mamba_checkpoint_cache.apply_all()
    mamba_checkpoint_step.apply_worker_patches()
    if gdn_ck_prefill_enabled():
        from . import gdn_ck

        gdn_ck.install()
    mamba_prefill_checkpoint.patch_gdn()
    mamba_prefill_checkpoint.patch_ple()


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-mamba-checkpoint",
        api_version=1,
        priority=57,
        capabilities=frozenset({"mamba-prefill-checkpoint"}),
        activate=activate,
    )
