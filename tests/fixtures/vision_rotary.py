# SPDX-License-Identifier: Apache-2.0
"""Check the optional FlashAttention reference used by vision kernel tests."""

from importlib import import_module

import pytest


def require_rotary_kernel():
    name = "flash_attn.ops.triton.rotary"
    try:
        rotary = import_module(name)
    except ModuleNotFoundError as exc:
        # A broken installation or an unrelated missing dependency should fail.
        if exc.name != name and not name.startswith(f"{exc.name}."):
            raise
        pytest.skip(f"optional {name} is unavailable")
    kernel = getattr(rotary, "rotary_kernel", None)
    if not callable(getattr(kernel, "__getitem__", None)):
        pytest.skip(f"{name} has no launchable rotary_kernel")
    return rotary
