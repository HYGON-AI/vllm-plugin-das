# SPDX-License-Identifier: Apache-2.0
"""Shared source guard for the Marlin bridge and the deferred reduction."""

import inspect
import json
import logging
from functools import cache
from pathlib import Path

from .._hash import sha256_file

_POLICY_PATH = Path(__file__).resolve().parents[1] / "policy" / "moe.json"


def _native_packet(packet, namespace, name):
    # The packet object can survive a replacement of its callable payload.
    import torch

    return (type(packet) is torch._ops.OpOverloadPacket
            and inspect.isbuiltin(packet.op)
            and packet.op.__module__ == f"torch._ops.{namespace}"
            and packet.op.__name__ == name)


def _matches_source(methods):
    # Compare once at installation. A preinstalled code rewrite can keep the
    # original function, module and even both code names.
    path = methods[0].__globals__.get("__file__")
    if not path:
        return False
    try:
        module = compile(Path(path).read_bytes(), path, "exec", dont_inherit=True)
    except OSError:
        return False

    def codes(parent):
        for item in parent.co_consts:
            if inspect.iscode(item):
                yield item
                yield from codes(item)

    return {fn.__code__ for fn in methods}.issubset(codes(module))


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
