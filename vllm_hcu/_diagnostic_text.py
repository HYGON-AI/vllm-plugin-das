# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared display formatting, independent of patch package initialization."""

import hashlib
import re


def display_target(value: object) -> str:
    """Mark hidden tokens without pointing to a real sibling path or ID."""

    def label(match: re.Match) -> str:
        token = match.group()
        kind = "HIP runtime" if "hip" in token.lower() else "backend"
        ref = hashlib.sha256(token.encode()).hexdigest()[:10]
        return f"[redacted]<{kind}:{ref}>"

    return re.sub(
        r"(?<![a-z0-9])(?:(?:lib)?amdhip64(?:\.so)?|amd)(?![a-z0-9])",
        label,
        str(value),
        flags=re.I,
    )
