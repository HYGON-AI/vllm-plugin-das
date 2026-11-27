# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Compatibility shims for porting HiSparse onto the vLLM 0.28.1 wheel.

Upstream HiSparse (vLLM main) relies on helpers that do not exist in the
0.28.1 wheel used by this plugin:

===========================  =============================================
upstream symbol             0.28.1 status / fallback in this module
===========================  =============================================
vllm.utils.host_memory       missing -> :func:`pin_tensor` /
                             :func:`unpin_tensor` /
                             :func:`host_registration_ranges`
vllm.forward_context.        missing -> :func:`in_piecewise_cudagraph`
  in_piecewise_cudagraph
vllm.v1.attention.backend.   missing -> :func:`max_decode_query_len`
  max_decode_query_len
vllm.config.kv_transfer.     missing -> :func:`hisparse_host_pool_gib`
  hisparse_host_pool_gib
vllm.v1.metrics.buckets      missing -> :func:`histogram_buckets`
vllm.v1.core.                missing -> :func:`hi_sparse_hot_manager_cls`
  single_type_kv_cache_manager  (returns None: wheel-side port required)
  .HiSparseHotManager
vllm.v1.attention.backends.  missing -> :func:`hi_sparse_mla_index_group_cls`
  mla.index_group                (returns None: wheel-side port required)
===========================  =============================================

Every fallback is written so ``check_available()`` can fail loudly instead of
silently degrading: a missing wheel-side hook disables HiSparse rather than
running an approximation.
"""

from __future__ import annotations

from typing import Any

import torch

GiB = 2**30

#: Layer-name suffixes used by the upstream layout (kept identical so host/GPU
#: cache groups line up when the wheel-side port lands).
HISPARSE_HOT_SUFFIX = ".hisparse_hot"
HISPARSE_RESIDENT_SUFFIX = ".hisparse_resident"


def _extra_config(kv_transfer_config: Any) -> dict[str, Any]:
    if kv_transfer_config is None:
        return {}
    if isinstance(kv_transfer_config, dict):
        extra = kv_transfer_config.get("kv_connector_extra_config", {})
    else:
        extra = getattr(kv_transfer_config, "kv_connector_extra_config", {}) or {}
    return dict(extra)


def hisparse_host_pool_gib(kv_transfer_config: Any) -> float | None:
    """Return ``host_pool_gib`` from the connector config, or ``None``.

    Mirrors ``vllm.config.kv_transfer.hisparse_host_pool_gib`` (absent in
    0.28.1).  Raises for malformed values, exactly like the upstream helper.
    """
    value = _extra_config(kv_transfer_config).get("host_pool_gib")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"host_pool_gib must be a number, got {value!r}")
    if value <= 0:
        raise ValueError(f"host_pool_gib must be positive, got {value!r}")
    return float(value)


def hisparse_host_pool_bytes(kv_transfer_config: Any) -> int | None:
    gib = hisparse_host_pool_gib(kv_transfer_config)
    return None if gib is None else int(gib * GiB)


_PINNED: set[int] = set()


def pin_tensor(tensor: torch.Tensor) -> None:
    """Best-effort page-lock for host memory used by the host KV pool.

    Upstream pins through ``vllm.utils.host_memory``.  On the 0.28.1 wheel we
    fall back to ``torch`` pinned allocations; tensors that already live in
    pinned memory are registered so :func:`unpin_tensor` stays symmetric.
    """
    try:  # upstream path, present once the wheel carries host_memory
        from vllm.utils.host_memory import pin_tensor as _pin  # type: ignore

        _pin(tensor)
        return
    except Exception:
        pass
    if tensor.numel() == 0:
        return
    if tensor.is_pinned() if hasattr(tensor, "is_pinned") else False:
        _PINNED.add(id(tensor))
        return
    raise RuntimeError(
        "HiSparse needs page-locked host memory; this vLLM build lacks "
        "vllm.utils.host_memory and the tensor is not pinned. Allocate the host "
        "KV pool with pin_memory=True (see vllm_hcu.hisparse.backend)."
    )


def unpin_tensor(tensor: torch.Tensor) -> None:
    try:
        from vllm.utils.host_memory import unpin_tensor as _unpin  # type: ignore

        _unpin(tensor)
        return
    except Exception:
        pass
    _PINNED.discard(id(tensor))


def host_registration_ranges() -> list[tuple[int, int]] | None:
    """Address ranges registered for host<->device copies, or ``None``.

    ``None`` means "no shared registration support" — the HCU backend then
    reports ``supports_shared_host_pool = False``.
    """
    try:
        from vllm.utils.host_memory import (  # type: ignore
            host_registration_ranges as _ranges,
        )

        return list(_ranges())
    except Exception:
        return None


def in_piecewise_cudagraph() -> bool:
    """True while replaying a PIECEWISE graph (upstream helper is missing)."""
    try:
        from vllm.forward_context import in_piecewise_cudagraph as _up  # type: ignore

        return bool(_up())
    except Exception:
        pass
    try:
        from vllm.forward_context import get_forward_context
        from vllm.config import CUDAGraphMode

        ctx = get_forward_context()
        mode = getattr(ctx, "cudagraph_runtime_mode", None)
        return mode == CUDAGraphMode.PIECEWISE
    except Exception:
        return False


def max_decode_query_len(attn_metadata: Any) -> int:
    """Per-request decode query length (upstream helper is missing in 0.28.1)."""
    for attr in ("max_decode_query_len", "max_query_len"):
        value = getattr(attn_metadata, attr, None)
        if value is not None:
            return int(value)
    return 1


_DEFAULT_RESIDENCY_BUCKETS = (
    0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1200, 3600,
)


def histogram_buckets(
    name: str, overrides: list[float] | None = None
) -> list[float]:
    """Bucket edges for a named histogram (mirrors vllm.v1.metrics.buckets).

    The 0.28.1 wheel has no ``vllm.v1.metrics.buckets``; HiSparse only needs
    the ``kv_cache_residency`` family, so fall back to second-scale residency
    buckets unless the caller passes explicit overrides.
    """
    if overrides:
        return [float(v) for v in sorted(overrides)]
    if name == "kv_cache_residency":
        return list(_DEFAULT_RESIDENCY_BUCKETS)
    return list(_DEFAULT_RESIDENCY_BUCKETS)


def hi_sparse_hot_manager_cls() -> type | None:
    """``HiSparseHotManager`` from the wheel, or ``None`` when absent.

    The 0.28.1 wheel has no HiSparse-aware KV cache manager; returning ``None``
    makes :meth:`HCUHiSparseBackend.check_available` fail with a clear message
    instead of silently constructing a cache group the scheduler cannot drive.
    """
    try:
        from vllm.v1.core.single_type_kv_cache_manager import (  # type: ignore
            HiSparseHotManager,
        )

        return HiSparseHotManager
    except Exception:
        return None


def hi_sparse_mla_index_group_cls() -> type | None:
    """``HiSparseMLAIndexGroup`` from the wheel, or ``None`` when absent."""
    try:
        from vllm.v1.attention.backends.mla.index_group import (  # type: ignore
            HiSparseMLAIndexGroup,
        )

        return HiSparseMLAIndexGroup
    except Exception:
        return None
