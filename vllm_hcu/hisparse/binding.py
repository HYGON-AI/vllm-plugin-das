# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Worker-side binding pieces of the HiSparse port (CPU-testable subset).

Provenance: adapted from ``vllm/v1/hisparse/binding.py`` at vLLM main (476 L,
snapshot in ``TASK-001/reference/upstream_hisparse/binding.py``).

Upstream binding does three jobs:

1. ``resolve_hisparse_specs``: pick one scheduler block size accepted by every
   sparse attention/indexer backend, give indexer layers the largest exact
   kernel page, then derive the resident/hot page layer configs.
2. ``fit_mamba_blocks_to_attention``: shrink prefix-caching Mamba blocks so they
   divide the attention block lcm.
3. ``allocate_hisparse_kv_caches`` / ``init_hisparse_kv_cache``: allocate the
   host pool and bind views (needs the runtime + worker allocator).

This port implements the pure decision logic of (1) and (2) — both are CPU-only
and unit-testable with duck-typed backends/layers — and leaves (3) to P2/P3 with
explicit ``NotImplementedError`` pointers.  (1)'s final step needs the manager
configs that 0.28.1 lacks, so it validates everything and then raises
``HisparseLayoutUnavailable`` carrying the reason.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import gcd, lcm
from typing import Any

import torch  # noqa: F401  (kept for API parity; heavy imports are lazy)

from . import compat
from .kv_cache_compat import KVCacheLayerConfig, is_mla_spec
from .layout import HisparseLayoutUnavailable, get_hisparse_source_layers


def is_mamba_spec(spec: Any) -> bool:
    """Whether a cache spec is a Mamba/state spec (duck-typed flag first)."""
    flag = getattr(spec, "is_mamba", None)
    if flag is not None:
        return bool(flag)
    try:
        from vllm.v1.kv_cache_interface import MambaSpec  # type: ignore

        return isinstance(spec, MambaSpec)
    except Exception:
        return False


def _prefix_cacheable(layer_config: KVCacheLayerConfig) -> bool:
    manager_cls = getattr(layer_config, "manager_cls", None)
    if manager_cls is None:
        return True  # unknown manager: assume cacheable, grouping validates later
    fn = getattr(manager_cls, "prefix_cacheable", None)
    if not callable(fn):
        return True
    return bool(fn(layer_config.manager_config))


def _mamba_prefill_checkpoint_alignment(vllm_config: Any) -> int:
    """Upstream ``get_mamba_prefill_checkpoint_alignment``; 0 when unavailable."""
    try:
        from vllm.model_executor.layers.mamba.abstract import (  # type: ignore
            get_mamba_prefill_checkpoint_alignment,
        )

        return int(get_mamba_prefill_checkpoint_alignment(vllm_config) or 0)
    except Exception:
        return 0


def largest_exact_kernel_block_size(
    block_size: int,
    backends: list[Any],
    specs: list[Any],
) -> int:
    """Largest exact kernel page all backends accept, as a multiple of ``block_size``.

    Ported verbatim from upstream ``_largest_exact_kernel_block_size``; backends
    are duck-typed (``get_supported_kernel_block_sizes(spec)``).
    """
    sizes: set[int] | None = None
    for backend, spec in zip(backends, specs):
        exact = {
            size
            for size in backend.get_supported_kernel_block_sizes(spec)
            if isinstance(size, int)
        }
        sizes = exact if sizes is None else sizes & exact
    return max(
        (size for size in sizes or () if size % block_size == 0), default=block_size
    )


def fit_mamba_blocks_to_attention(
    vllm_config: Any,
    layer_configs: dict[str, KVCacheLayerConfig],
    layers: Mapping[str, Any],
) -> dict[str, KVCacheLayerConfig]:
    """Shrink prefix-caching Mamba blocks that would grow the scheduler block.

    Ported from upstream: Mamba blocks start at ``cache_config.block_size`` which
    resized attention specs may no longer use; rebuild them at the largest size
    up to it that divides the attention blocks' lcm.
    """
    if not any(is_mamba_spec(lc.spec) for lc in layer_configs.values()):
        return layer_configs
    cache_config = vllm_config.cache_config
    if not getattr(cache_config, "enable_prefix_caching", False):
        return layer_configs
    attn_block_sizes = [
        lc.spec.block_size
        for lc in layer_configs.values()
        if not is_mamba_spec(lc.spec) and _prefix_cacheable(lc)
    ]
    if not attn_block_sizes:
        return layer_configs
    scheduler_block_size = lcm(*attn_block_sizes)
    step = lcm(gcd(*attn_block_sizes),
               _mamba_prefill_checkpoint_alignment(vllm_config) or 1)
    current = int(getattr(cache_config, "mamba_block_size", 0) or 0)
    block_size = max(
        (
            size
            for size in range(
                step, min(int(cache_config.block_size), scheduler_block_size) + 1, step
            )
            if scheduler_block_size % size == 0
        ),
        default=current,
    )
    if block_size == current:
        return layer_configs
    cache_config.mamba_block_size = block_size
    resized = dict(layer_configs)
    for name, lc in layer_configs.items():
        if not is_mamba_spec(lc.spec):
            continue
        new_config = layers[name].get_kv_cache_config(vllm_config)
        if new_config is None or not is_mamba_spec(new_config.spec):
            raise ValueError(
                f"layer {name!r} did not return a Mamba KV cache config while "
                "fitting Mamba blocks to the attention block size"
            )
        resized[name] = replace(new_config, is_draft=lc.is_draft)
    return resized


def resolve_hisparse_specs(
    vllm_config: Any,
    layer_configs: dict[str, KVCacheLayerConfig],
    attn_layers: Mapping[str, Any],
) -> dict[str, KVCacheLayerConfig]:
    """Resolve sparse/indexer block sizes and derive page layer configs.

    Ported up to the point where upstream calls
    ``get_hisparse_page_layer_configs``: that step needs the HiSparse manager
    configs (absent in 0.28.1), so this function raises
    :class:`HisparseLayoutUnavailable` there instead of guessing.
    """
    sparse_layers = get_hisparse_source_layers(layer_configs)
    if not sparse_layers:
        return layer_configs
    block_sizes = {lc.spec.block_size for lc in sparse_layers.values()}
    if len(block_sizes) != 1:
        raise ValueError("HiSparse requires one scheduler block size.")
    scheduler_block_size = block_sizes.pop()

    backends = []
    for name in sparse_layers:
        layer = attn_layers.get(name)
        getter = getattr(layer, "get_attn_backend", None)
        backends.append(getter() if callable(getter) else None)
    if any(backend is None for backend in backends):
        raise ValueError(
            "HiSparse needs an attention backend for every sparse source layer; "
            f"missing for {[n for n in sparse_layers if n not in attn_layers]}"
        )
    specs = [lc.spec for lc in sparse_layers.values()]
    try:
        block_size = _select_common_block_size(scheduler_block_size, backends, specs)
    except ValueError as error:
        raise ValueError(
            "HiSparse requires a GPU block size supported by every sparse "
            f"attention and indexer backend: {error}"
        ) from error

    indexer_specs = {
        name: lc.spec for name, lc in sparse_layers.items() if is_mla_spec(lc.spec)
    }
    indexer_block_size = largest_exact_kernel_block_size(
        block_size,
        [backends[i] for i, name in enumerate(sparse_layers) if name in indexer_specs],
        list(indexer_specs.values()),
    )
    sparse_resolved = {
        name: replace(
            lc,
            spec=lc.spec.copy_with_new_block_size(
                indexer_block_size if name in indexer_specs else block_size
            ),
        )
        for name, lc in sparse_layers.items()
    }
    raise HisparseLayoutUnavailable(
        "resolve_hisparse_specs resolved block sizes "
        f"(scheduler={block_size}, indexer={indexer_block_size}) but deriving the "
        "resident/hot page layer configs needs the HiSparse manager configs that "
        "the 0.28.1 wheel lacks; port them with the manager lease layer (P1/P2)."
    )


def _select_common_block_size(
    block_size: int, backends: list[Any], specs: list[Any]
) -> int:
    """Upstream ``select_common_block_size`` fallback (wheel helper missing).

    Intersects every backend's accepted block sizes and keeps the largest that
    divides / is divided by the scheduler block size; falls back to the
    scheduler block size when no backend exposes the API.
    """
    accepted: set[int] | None = None
    for backend, spec in zip(backends, specs):
        getter = getattr(backend, "get_supported_kernel_block_sizes", None)
        if not callable(getter):
            return block_size
        sizes = {int(s) for s in getter(spec) if isinstance(s, int)}
        accepted = sizes if accepted is None else accepted & sizes
    candidates = sorted(
        s for s in (accepted or set()) if s % block_size == 0 or block_size % s == 0
    )
    if not candidates:
        raise ValueError(
            f"no common kernel block size for scheduler block {block_size}"
        )
    return candidates[-1]


def allocate_hisparse_kv_caches(*args: Any, **kwargs: Any) -> Any:
    """Host-pool allocation + view binding (P2/P3)."""
    raise NotImplementedError(
        "allocate_hisparse_kv_caches needs HiSparseHostPool + the worker "
        "allocate_kv_cache/create_kv_cache_views path; ported in P3 together with "
        "the connector (see MIGRATION §11-§13)."
    )


def init_hisparse_kv_cache(*args: Any, **kwargs: Any) -> Any:
    """Worker cache init (P3)."""
    raise NotImplementedError(
        "init_hisparse_kv_cache needs the HiSparse runtime host pool, backend "
        "validation and BlockTables wiring; P3 work."
    )


__all__ = [
    "is_mamba_spec",
    "largest_exact_kernel_block_size",
    "fit_mamba_blocks_to_attention",
    "resolve_hisparse_specs",
    "allocate_hisparse_kv_caches",
    "init_hisparse_kv_cache",
]
