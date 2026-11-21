# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Skip the DSA indexer decode scorer's full-logits clamp pass.

Why
---
The 2026-11-21 128k decode trace (rank1) showed 648 clamp kernels of
~1.097 ms each (710.7 ms over 52 decode steps, ~10% of all GPU time).  Every
one of them sits on the compute stream between

    deepgemm::paged_mqa_logits_fp8<e4m3, 1, 32, 128, 64, 256>
    vectorized_elementwise_kernel<launch_clamp_scalar>     <-- 1.097 ms
    topKPerRowDecode<1024, true, false, false>

i.e. inside the sparse-indexer decode scoring pipeline, once per DSA layer
per step.

The wheel's decode entry point
``vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`` calls
``rocm_fp8_paged_mqa_logits(...)`` **without** ``clean_logits``, so the
LightOp sink (``lightop/attention/mqa.py::paged_mqa_logits``) falls back to
its ``clean_logits=True`` default: a full-logits clamp pass whose result no
HCU decode consumer reads (top-k is row-bounded and gathers only selected
columns).  The other two scorers' call sites already pass
``clean_logits=False`` explicitly, which is why
``VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS`` had no effect on this path at all --
the env never reached the wheel call site.

What
----
Wrap ``lightop.attention.mqa.paged_mqa_logits``: when a **decode** call does
not pass ``clean_logits`` explicitly, inject the env- resolved value
(default ``False`` = skip the clamp).  Explicit arguments are never touched;
prefill calls (``is_prefill=True``) are left on the stock default.  The
wrapper preserves the upstream signature.

Env: ``VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS=1`` restores the legacy
``clean_logits=True`` behaviour for an A/B (the same env the plugin's own
scorer call sites already honour).
"""

from __future__ import annotations

import functools
import os
from types import ModuleType

from ._common import (
    load_exact_module,
    require_callable,
    require_positional_signature,
)

TARGET_MODULE = "lightop.attention.mqa"
PATCH_ID = "platform.core_fix.lightop_indexer_clean_logits"
TARGETS = (f"{TARGET_MODULE}.paged_mqa_logits",)
_MARKER = "_vllm_hcu_lightop_indexer_clean_logits_applied"
_WRAPPER = "_vllm_hcu_lightop_indexer_clean_logits_wrapper"
_ENV = "VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS"

# Position in lightop's signature:
#   paged_mqa_logits(q, fused_kv_cache, weights, context_lens, block_table,
#                    schedule_meta, max_context_len, clean_logits=True,
#                    is_prefill=False)
_CLEAN_POS = 7
_PREFILL_POS = 8


def _clean_logits_requested() -> bool:
    return os.environ.get(_ENV, "False").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def _is_prefill_call(args: tuple, kwargs: dict) -> bool:
    if "is_prefill" in kwargs:
        return bool(kwargs["is_prefill"])
    if len(args) > _PREFILL_POS:
        return bool(args[_PREFILL_POS])
    return False


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    original = require_callable(target, "paged_mqa_logits", TARGETS[0])
    require_positional_signature(
        original,
        TARGETS[0],
        [
            "q",
            "fused_kv_cache",
            "weights",
            "context_lens",
            "block_table",
            "schedule_meta",
            "max_context_len",
            "clean_logits",
            "is_prefill",
        ],
    )

    @functools.wraps(original)
    def paged_mqa_logits(*args, **kwargs):
        provided = "clean_logits" in kwargs or len(args) > _CLEAN_POS
        if not provided and not _is_prefill_call(args, kwargs):
            # Decode scorer: skip the full-logits clamp pass unless the
            # operator explicitly asked for legacy cleaning.
            kwargs["clean_logits"] = _clean_logits_requested()
        return original(*args, **kwargs)

    setattr(paged_mqa_logits, _WRAPPER, True)
    target.paged_mqa_logits = paged_mqa_logits
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply",
    "apply_to_module",
]
