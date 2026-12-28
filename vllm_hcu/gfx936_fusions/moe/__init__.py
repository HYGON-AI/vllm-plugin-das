# SPDX-License-Identifier: Apache-2.0
"""Shared source guard for the Marlin bridge and the deferred reduction."""

import json
import logging
from functools import cache
from pathlib import Path

from .._hash import sha256_file

_POLICY_PATH = Path(__file__).resolve().parents[1] / "policy" / "moe.json"


@cache
def _warn_incompatible():
    logging.getLogger(__name__).warning(
        "Skipping gfx936 MoE fusions: aiter.fused_moe_c is missing or differs from the "
        "validated source. Keeping the native activation and reduction."
    )


def verified_policy(aiter):
    """Fail closed for both hooks before either rewrites unknown AITER code."""
    policy = json.loads(_POLICY_PATH.read_text())
    source = getattr(aiter, "__file__", None)
    if source:
        try:
            digest = sha256_file(source)
        except OSError:
            pass
        else:
            if digest == policy["aiter_sha256"]:
                return policy
    _warn_incompatible()
    return None
