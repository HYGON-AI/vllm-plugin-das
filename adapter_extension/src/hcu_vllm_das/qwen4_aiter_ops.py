# SPDX-License-Identifier: Apache-2.0
"""Optional prebuilt gfx936 ops. Resolve before launch; never retry a stateful op."""

import logging
import os
from functools import cache
from importlib import import_module
from pathlib import Path

import torch

from .environment import qwen4_optional_ops_enabled

_LOG = logging.getLogger(__name__)


@cache
def prebuilt(device, module, op, library, override):
    if not qwen4_optional_ops_enabled() or device.type != "cuda" or os.getenv(override):
        return None
    if os.getenv("VLLM_HCU_QWEN4_AITER_OPS", "1") == "0":
        return None
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return None
    try:
        package = import_module("aiter")
        root = vars(package).get("__file__")
        if not root or not (Path(root).parent / "jit" / f"module_{library}.so").is_file():
            return None
        fn = vars(import_module(f"aiter.ops.{module}")).get(op)
    except (ImportError, OSError):
        return None
    if not callable(fn):
        return None
    _LOG.info("Using AITER gfx936 %s", op)
    return fn
