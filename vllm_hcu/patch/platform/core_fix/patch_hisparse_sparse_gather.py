# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Install the opt-in HiSparse sparse-MLA gather wrapper at its import boundary.

The compaction must wrap ``vllm_hcu.v1.attention.ops.flashmla.flash_mla_sparse_fwd``
*before* model code does ``from ... import flash_mla_sparse_fwd``.  Doing it from
platform activation imports the ops module too early (circular import), so this
adapter runs on the ops module's own import boundary through the coordinator.
Enabled with ``VLLM_HCU_HISPARSE_GATHER=1`` or the residency protocol flag.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType

from ._common import load_exact_module

TARGET_MODULE = "vllm_hcu.model_executor.layers.deepseek_v4_attention"
PATCH_ID = "platform.core_fix.hisparse_sparse_gather"
TARGETS = (TARGET_MODULE, "vllm_hcu.v1.attention.ops.flashmla")
_ENV = "VLLM_HCU_HISPARSE_GATHER"
_MARKER = "_hcu_hisparse_gather_installed"

logger = logging.getLogger(__name__)


def apply_to_module(module: ModuleType | None = None) -> bool:
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
        return False
    if (os.environ.get(_ENV) != "1"
            and os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") != "1"):
        return False
    name = module.__name__ if module is not None and module.__name__ in TARGETS else TARGET_MODULE
    target = load_exact_module(name, module)
    if getattr(target, _MARKER, False):
        return False
    from vllm_hcu.hisparse import sparse_gather

    if not hasattr(target, "flash_mla_sparse_fwd"):
        return False
    # Wrap the ops-module entry point (late imports resolve it at call time) and
    # also the already-bound module-level name in the model executor.
    from vllm_hcu.v1.attention.ops import flashmla as _ops

    for holder in (target, _ops):
        fn = getattr(holder, "flash_mla_sparse_fwd", None)
        if fn is None or getattr(fn, "_hcu_hisparse_wrapped", False):
            continue

        holder.flash_mla_sparse_fwd = sparse_gather.wrap_sparse_fwd(fn)
    setattr(target, _MARKER, True)
    logger.warning(
        "HiSparse sparse-gather installed on %s.flash_mla_sparse_fwd "
        "(VLLM_HCU_HISPARSE_RESIDENCY/GATHER): KV argument compacted per step from top-k "
        "indices (exact, opt-in)",
        TARGET_MODULE,
    )
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(module)


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply_to_module", "apply"]
