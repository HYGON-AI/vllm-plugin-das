# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""FlashAttention distribution checks without importing native attention code."""

import importlib.metadata as importlib_metadata
from functools import cache

import torch

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version


# This range describes the Python/native API line exercised by the plugin. It
# does not attest that a particular vendor artifact contains the native
# long-prefill gather workspace fix; deployment images must validate that
# binary capability separately.
_FLASH_ATTN_COMPATIBLE_VERSIONS = SpecifierSet(
    ">=2.8.4,<2.9", prereleases=False
)


@cache
def supports_legacy_strided_e5m2_pa(device: torch.device) -> bool:
    """Recognize the qualified gfx936 native PA ABI before contiguous PA.

    Qualification covers D256/KV2/GQA8 single-token E5M2 decode, high page
    IDs beyond 2 GiB, scalar descales and changed-input Graph replay. The
    caller must check those geometry/semantic restrictions independently.
    Unknown builds retain the contiguous-ABI address guard.
    """
    if device.type != "cuda":
        return False
    try:
        actual = importlib_metadata.version("flash_attn")
    except importlib_metadata.PackageNotFoundError:
        return False
    if actual != "2.8.4+dtk2610.torch2110.2611140208.g38948d":
        return False
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":", 1)[0] == "gfx936"


def require_compatible_flash_attn() -> None:
    try:
        actual = importlib_metadata.version("flash_attn")
    except importlib_metadata.PackageNotFoundError:
        actual = None

    try:
        parsed = None if actual is None else Version(actual)
    except InvalidVersion as exc:
        raise RuntimeError(
            f"Invalid flash_attn distribution version: {actual!r}"
        ) from exc

    if parsed is None or parsed not in _FLASH_ATTN_COMPATIBLE_VERSIONS:
        raise RuntimeError(
            "HCU requires a compatible flash_attn release "
            f"({_FLASH_ATTN_COMPATIBLE_VERSIONS}); found {actual!r}. "
            "The deployed vendor wheel must separately be validated for "
            "native long-prefill gather."
        )
