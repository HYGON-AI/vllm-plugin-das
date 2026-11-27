# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Allow long max_model_len with a capped GPU KV cache (HiSparse memory split).

Wheel 0.28.1 refuses to start when one request at ``max_model_len`` cannot fit in
the GPU KV cache, even though a HiSparse/offload setup keeps only the working set
resident.  With ``VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK=1`` this adapter disables
just that conservative check so the memory-split experiments (16 GiB total KV,
1000k model_len, 128k real workload) can run.  The scheduler still enforces the
real per-step block availability, so an over-long request simply fails to admit.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType

from ._common import load_exact_module

TARGET_MODULE = "vllm.v1.core.kv_cache_utils"
PATCH_ID = "platform.core_fix.hisparse_kv_limits"
TARGETS = (TARGET_MODULE,)
_ENV = "VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK"
_MARKER = "_hcu_hisparse_skip_maxlen"

logger = logging.getLogger(__name__)


def apply_to_module(module: ModuleType | None = None) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    if os.environ.get(_ENV, "0") != "1":
        return False
    fn = getattr(target, "_check_enough_kv_cache_memory", None)
    if fn is None:
        return False

    def wrapped(*args, **kwargs):
        return None

    target._check_enough_kv_cache_memory = wrapped
    setattr(target, _MARKER, True)
    logger.warning(
        "HiSparse: disabled the max_model_len KV-capacity check (%s=1); the "
        "scheduler still enforces per-step block availability", _ENV
    )
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(module)

__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply_to_module", "apply"]
