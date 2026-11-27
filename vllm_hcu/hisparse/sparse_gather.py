# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Plugin-only sparse MLA gather: exact compaction of the kernel's KV argument.

Why
---
Upstream HiSparse's data plane ("pull only the sparse top-k pages each step")
depends on four compiled ``_C_cache_ops`` kernels plus a patched sparse-MLA
kernel that consumes *physical* top-k indices (see
``reference/UPSTREAM_HISPARSE_DESIGN.md`` and vLLM main
``v1/attention/backends/mla/index_group.py`` / ``v1/hisparse/runtime.py:1009``).
The 0.28.1 wheel (and vllm-hcu, keeping the wheel untouched) has neither.

What this module does
---------------------
``flash_mla_sparse_fwd(q, kv, indices, ...)`` only touches ``kv`` rows named by
``indices``.  So the same effect is reachable at the python boundary:

1. take the logical/global row ``indices`` of one step,
2. build a compact scratch tensor holding exactly the referenced rows — from the
   GPU cache and/or from a :class:`HostRowSource` (rows that currently live in
   host memory),
3. remap ``indices`` to the scratch rows (invalid entries point at a zeroed
   dummy row),
4. call the unchanged kernel with the scratch tensor.

This is the building block for per-step sparse paging: once the residency
bookkeeping decides which rows are host-resident, the gather transparently
fetches only those. With ``VLLM_HCU_HISPARSE_GATHER=1`` or
``VLLM_HCU_HISPARSE_RESIDENCY=1`` the wrapper is installed;
the compaction is mathematically exact, so default behaviour is unchanged when
the env is off.

``LAST_STATS`` records the most recent call's row counts for diagnostics.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch

LAST_STATS: dict[str, int] = {}

logger = logging.getLogger(__name__)

#: row-id host sources keyed by the KV cache tensor's data pointer.
_HOST_SOURCES: dict[int, "HostRowSource"] = {}


def install_row_source(
    kv: torch.Tensor, row_ids: torch.Tensor, *, zero_gpu: bool = True
) -> "HostRowSource":
    """Move selected KV rows to host memory and register them for the gather.

    With ``zero_gpu`` the GPU copies are zeroed, so any bug that reads them
    directly (instead of through :func:`build_compact_cache`/the wrapper) shows up
    as wrong outputs instead of silently reading stale data.  This is the seam
    the residency bookkeeping uses to declare "these rows live in host".
    """
    source = HostRowSource.from_cache_rows(kv, row_ids)
    if zero_gpu and int(source.row_ids.numel()):
        flat = kv.reshape(-1, kv.shape[-1])
        flat[source.row_ids.to(flat.device)] = 0
    _HOST_SOURCES[kv.data_ptr()] = source
    return source


def get_row_source(kv: torch.Tensor) -> "HostRowSource | None":
    return _HOST_SOURCES.get(kv.data_ptr())


def clear_row_sources() -> None:
    _HOST_SOURCES.clear()


def register_row_source(kv: torch.Tensor, source: "HostRowSource | None") -> None:
    """Bind an existing host provider without copying or clearing cache rows."""
    if source is None:
        _HOST_SOURCES.pop(kv.data_ptr(), None)
    else:
        _HOST_SOURCES[kv.data_ptr()] = source


def build_compact_cache(
    kv: torch.Tensor,
    indices: torch.Tensor,
    host_source: "HostRowSource | None" = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact the KV rows referenced by ``indices`` into a scratch tensor.

    Args:
        kv: kernel KV cache, any leading shape, last dim = row width; rows are
            indexed as ``kv.reshape(-1, width)``.
        indices: integer tensor of global row ids; negative entries are invalid.
        host_source: optional provider of host-resident rows; its rows override
            the GPU copy for the ids it owns.

    Returns:
        ``(scratch, remapped_index, unique_rows)`` where ``scratch`` has
        ``unique_rows.numel() + 1`` rows (last row zeroed for invalid indices)
        and ``remapped_index`` has ``indices``' shape.
    """
    width = kv.shape[-1]
    flat = indices.reshape(-1)
    valid = flat >= 0
    uniq = torch.unique(flat[valid], sorted=True) if bool(valid.any()) else flat[:0]
    num_rows = int(uniq.numel())
    scratch = torch.zeros(
        (num_rows + 1, width), dtype=kv.dtype, device=kv.device
    )
    if num_rows:
        flat_kv = kv.reshape(-1, width)
        rows = uniq.to(flat_kv.device, non_blocking=True)
        vals = flat_kv.index_select(0, rows)
        if host_source is not None:
            host_ids, host_vals = host_source.fetch(rows)
            if int(host_ids.numel()):
                pos = torch.searchsorted(rows, host_ids.to(rows.device))
                vals = vals.clone()
                vals[pos] = host_vals
        scratch[:num_rows].copy_(vals)
    remapped = torch.full_like(flat, num_rows)
    if num_rows:
        remapped[valid] = torch.searchsorted(uniq, flat[valid].to(uniq.device)).to(remapped.dtype)
    LAST_STATS.clear()
    LAST_STATS.update(
        rows=num_rows,
        invalid=int((~valid).sum().item()),
        width=int(width),
    )
    return scratch, remapped.view_as(indices), uniq


@dataclass
class HostRowSource:
    """Rows of one KV cache that currently live in host memory.

    ``row_ids`` must be sorted ascending (CPU) and ``host_rows`` holds the
    matching rows on any device/backing (e.g. a pinned host pool).
    """

    row_ids: torch.Tensor
    host_rows: torch.Tensor

    def __post_init__(self) -> None:
        if self.row_ids.dim() != 1:
            raise ValueError("row_ids must be 1-D")
        if self.host_rows.shape[0] != self.row_ids.numel():
            raise ValueError(
                f"host_rows has {self.host_rows.shape[0]} rows but "
                f"{self.row_ids.numel()} ids"
            )

    def fetch(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(rows_found, host_values)`` for the host-resident subset."""
        if self.row_ids.numel() == 0:
            return rows[:0], self.host_rows[:0].to(rows.device)
        # Resolve ownership where its small metadata lives, then move only the
        # selected payload. Never materialize the entire host pool on device.
        lookup_rows = rows.to(self.row_ids.device)
        pos = torch.searchsorted(self.row_ids, lookup_rows)
        pos_clamped = pos.clamp(max=self.row_ids.numel() - 1)
        hit = self.row_ids[pos_clamped] == lookup_rows
        selected = pos_clamped[hit].to(self.host_rows.device, dtype=torch.int64)
        values = self.host_rows.index_select(0, selected).to(rows.device, non_blocking=False)
        return rows[hit.to(rows.device)], values

    @classmethod
    def from_cache_rows(
        cls, kv: torch.Tensor, row_ids: torch.Tensor
    ) -> "HostRowSource":
        """Copy the given rows out of ``kv`` into host memory (pageable here)."""
        width = kv.shape[-1]
        flat = kv.reshape(-1, width)
        ids = torch.unique(row_ids.to(flat.device), sorted=True)
        host_rows = flat.index_select(0, ids).to("cpu").contiguous()
        return cls(row_ids=ids.to("cpu"), host_rows=host_rows)


def gather_enabled() -> bool:
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
        return False
    return (os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") == "1"
            or os.environ.get("VLLM_HCU_HISPARSE_GATHER") == "1")


def wrap_sparse_fwd(inner):
    """Wrap one holder once; preserve exact arguments when both flags are off."""
    if getattr(inner, "_hcu_hisparse_wrapped", False):
        return inner

    @wraps(inner)
    def wrapped(q, kv, indices, sm_scale, *args: Any, **kwargs: Any):
        if not gather_enabled():
            return inner(q, kv, indices, sm_scale, *args, **kwargs)
        if os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") == "1":
            from .integration.attention_patch import layer_context, forward_hook
            context = layer_context(kv)
            if context is not None:
                return forward_hook(q, kv, indices, sm_scale, *args, inner=inner, **kwargs, **context)
        host_source = kwargs.pop("host_source", None)
        if host_source is None:
            host_source = get_row_source(kv)
        scratch, remapped, _ = build_compact_cache(kv, indices, host_source)
        # Zero scratch rows are useful to reference gathers, but are real keys
        # to attention. Preserve the kernel mask so padding never enters softmax.
        kernel_indices = torch.where(indices >= 0, remapped, -1)
        return inner(q, scratch, kernel_indices, sm_scale, *args, **kwargs)

    wrapped._hcu_hisparse_wrapped = True
    return wrapped


def install() -> bool:
    """Install on the ops entry and already-imported holders, idempotently."""
    from vllm_hcu.v1.attention.ops import flashmla as fm

    changed = not getattr(fm.flash_mla_sparse_fwd, "_hcu_hisparse_wrapped", False)
    fm.flash_mla_sparse_fwd = wrap_sparse_fwd(fm.flash_mla_sparse_fwd)
    # Also rebind holders that already imported the function by value.
    import sys as _sys

    for mod_name in (
        "vllm.v1.attention.backends.mla.flashmla_sparse",
        "vllm_hcu.v1.attention.backends.mla.flashmla_sparse",
        "vllm_hcu.model_executor.layers.deepseek_v4_attention",
    ):
        mod = _sys.modules.get(mod_name)
        if mod is None:
            continue
        fn = getattr(mod, "flash_mla_sparse_fwd", None)
        if fn is None:
            continue
        if getattr(fn, "_hcu_hisparse_wrapped", False):
            continue

        mod.flash_mla_sparse_fwd = wrap_sparse_fwd(fn)
        changed = True
    if changed:
        logger.warning(
            "HiSparse sparse-gather installed: sparse-MLA KV argument is compacted "
            "per step from top-k indices (VLLM_HCU_HISPARSE_RESIDENCY/GATHER)"
        )
    return changed


def install_from_env() -> bool:
    if not gather_enabled():
        return False
    try:
        return install()
    except Exception:  # pragma: no cover - diagnostics only
        return False


__all__ = [
    "install_row_source",
    "get_row_source",
    "clear_row_sources",
    "register_row_source",
    "gather_enabled",
    "wrap_sparse_fwd",
    "LAST_STATS",
    "HostRowSource",
    "build_compact_cache",
    "install",
    "install_from_env",
]
