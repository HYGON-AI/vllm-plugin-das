# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Per-call memo for ``mamba_get_block_table_tensor`` (Kimi-K3 GDN/KDA metadata).

Why
---
Every KDA attention builder calls
``gdn_attn.GDNAttentionMetadataBuilder.build`` -> ``mamba_get_block_table_tensor``
once per layer per step (69 builders in the deployed Kimi-K3.1 config).  The
function's inputs -- ``CommonAttentionMetadata.block_table_tensor``,
``seq_lens``, this layer's ``kv_cache_spec`` and ``mamba_cache_mode`` -- are
identical for every builder that participates in one
``build_attn_metadata`` call, yet each call re-runs the sequence-length
division, the ``clamp_`` and (in the ``align`` mode) an ``arange`` + gather
``aten::index`` over the block table.

In the 2026-11-21 128k bs32 decode trace this showed up as 6,720
``aten::index`` calls (~1.4-2.0 s CPU) plus the repeated block-table clamps,
all attributed to this one function below ``gdn_attn.build``.

What
----
A module-level memo keyed by
``(epoch, id/ptr of block_table, id/ptr/shape of seq_lens, id(kv_cache_spec),
mamba_cache_mode)``.  The epoch is bumped once per
``vllm.v1.worker.gpu.attn_utils.build_attn_metadata`` call by the KDA btr
patch, so a hit can only ever reuse a value derived from the *same* step
inputs.  The memo is never active while a CUDA graph is being captured: the
captured code path must stay byte-identical to stock.

Env: ``VLLM_HCU_K3_GDN_TABLE_MEMO=0`` disables the memo (kill switch; the
memo is on by default because it cannot change the returned values).
"""

from __future__ import annotations

import functools
import os
from types import ModuleType
from typing import Any

from ._common import (
    load_exact_module,
    require_callable,
    require_exact_signature,
)

TARGET_MODULE = "vllm.v1.attention.backends.utils"
PATCH_ID = "worker.op_opt.kimi_k3.gdn_block_table_memo"
TARGETS = (f"{TARGET_MODULE}.mamba_get_block_table_tensor",)
_MARKER = "_vllm_hcu_kimi_k3_gdn_table_memo_applied"
_WRAPPER = "_vllm_hcu_kimi_k3_gdn_table_memo_wrapper"
_ENV = "VLLM_HCU_K3_GDN_TABLE_MEMO"

_EPOCH = 0
_MEMO: dict[tuple, Any] = {}
_STATS = {"hits": 0, "misses": 0, "bypass": 0}


def _enabled() -> bool:
    return os.environ.get(_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def begin_call() -> int:
    """Start a new ``build_attn_metadata`` call: drop the previous step's memo."""
    global _EPOCH
    _EPOCH += 1
    _MEMO.clear()
    return _EPOCH


def memo_stats() -> dict[str, int]:
    return dict(_STATS)


def reset_memo_state() -> None:
    """Test/diagnostic helper: forget the epoch, the memo and the counters."""
    global _EPOCH
    _EPOCH = 0
    _MEMO.clear()
    for key in _STATS:
        _STATS[key] = 0


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _wrap(original):
    """Return the memoising wrapper for ``original`` (pure, unit-testable)."""

    @functools.wraps(original)
    def memo_get_block_table_tensor(
        block_table: Any,
        seq_lens: Any,
        kv_cache_spec: Any,
        mamba_cache_mode: Any,
    ):
        if not _enabled():
            return original(block_table, seq_lens, kv_cache_spec, mamba_cache_mode)
        if _capturing():
            _STATS["bypass"] += 1
            return original(block_table, seq_lens, kv_cache_spec, mamba_cache_mode)
        try:
            seq_shape = (tuple(seq_lens.shape),)
            key = (
                _EPOCH,
                id(block_table),
                block_table.data_ptr(),
                id(seq_lens),
                seq_lens.data_ptr(),
                seq_shape,
                id(kv_cache_spec),
                str(mamba_cache_mode),
            )
        except Exception:
            # Unknown tensor-like inputs: never risk a wrong hit.
            _STATS["bypass"] += 1
            return original(block_table, seq_lens, kv_cache_spec, mamba_cache_mode)
        cached = _MEMO.get(key)
        if cached is not None:
            _STATS["hits"] += 1
            return cached
        result = original(block_table, seq_lens, kv_cache_spec, mamba_cache_mode)
        _STATS["misses"] += 1
        if len(_MEMO) >= 512:
            _MEMO.clear()
        _MEMO[key] = result
        return result

    return memo_get_block_table_tensor


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    original = require_callable(
        target, "mamba_get_block_table_tensor", TARGETS[0]
    )
    if getattr(original, _WRAPPER, False):
        return False
    require_exact_signature(
        original,
        TARGETS[0],
        positional=("block_table", "seq_lens", "kv_cache_spec", "mamba_cache_mode"),
    )
    wrapper = _wrap(original)
    setattr(wrapper, _WRAPPER, True)
    target.mamba_get_block_table_tensor = wrapper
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
    "begin_call",
    "memo_stats",
    "reset_memo_state",
]
