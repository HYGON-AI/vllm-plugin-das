# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse layout: host-pool sizing and group partitioning (HCU port, P1).

Provenance: adapted from ``vllm/v1/hisparse/layout.py`` at vLLM main
(484-529 L; snapshot in ``TASK-001/reference/upstream_hisparse/layout.py``).
Only the parts that are pure CPU arithmetic are ported here; the group
*assembly* functions need the wheel's KV-cache planning + manager registry
(``get_kv_cache_groups``, ``_pool_bytes_per_block``, ``HiSparseSourceManager``),
which the deployed 0.28.1 wheel does not have.  Those are the P1-remainder and
raise :class:`HisparseLayoutUnavailable` with a precise pointer instead of
guessing allocation formulas.

Ported and CPU-tested:
  * ``HISPARSE_HOT_SUFFIX`` / ``HISPARSE_RESIDENT_SUFFIX``
  * ``_is_sparse_spec`` / ``get_hisparse_source_layers`` / ``_partition_hisparse_specs``
  * ``get_hisparse_host_pool_bytes``
  * ``use_shared_hisparse_host_pool`` (always False on HCU: no host registration)
  * ``get_hisparse_host_block_stride``
  * ``create_hisparse_layout`` (host pool sizing + max_model_len sanity check)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from . import compat
from .kv_cache_compat import (
    HiSparseLayout,
    KVCacheGroup,
    KVCacheLayerConfig,
    is_mla_spec,
)

HISPARSE_HOT_SUFFIX = ".hisparse_hot"
HISPARSE_RESIDENT_SUFFIX = ".hisparse_resident"

# DeepGEMM reads indexer pages through TMA.
INDEXER_PAGE_ALIGNMENT = 16
#: Alignment of the shared host offload region (upstream
#: ``SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT``; only used when a shared pool is
#: supported, which HCU currently is not).
SHARED_HOST_BLOCK_ALIGNMENT = 2 * 1024 * 1024

GiB_bytes = 2**30


class HisparseLayoutUnavailable(NotImplementedError):
    """A layout step needs wheel APIs that 0.28.1 does not provide (P1-remainder)."""


@dataclass(frozen=True, slots=True)
class HostPoolSizing:
    """Result of sizing the HiSparse host pool (no tensors allocated)."""

    host_num_blocks: int
    host_block_stride: int
    shared_host_pool: bool
    logical_block_bytes: int


def _is_sparse_spec(spec: Any) -> bool:
    """Whether a spec participates in a sparse index group."""
    return getattr(spec, "cache_role", None) is not None


def get_hisparse_source_layers(
    layer_configs: Mapping[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """The layers participating in HiSparse as a sparse source or indexer."""
    for layer in layer_configs.values():
        spec = layer.spec
        if getattr(spec, "model_version", None) == "deepseek_v4":
            raise ValueError("HiSparse does not support DeepSeek V4.")
    source: dict[str, KVCacheLayerConfig] = {}
    for name, layer in layer_configs.items():
        if not _is_sparse_spec(layer.spec):
            continue
        manager_cls = getattr(layer, "manager_cls", None)
        if manager_cls is not None and not _is_full_attention_manager(manager_cls):
            continue
        source[name] = layer
    return source


def _is_full_attention_manager(manager_cls: Any) -> bool:
    """Whether a manager is a full-attention manager, if the wheel can tell us."""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import (  # type: ignore
            FullAttentionManager,
        )
    except Exception:
        return True  # cannot classify -> accept, grouping validates later
    if not isinstance(manager_cls, type):
        return True  # opaque placeholder (tests/shim): accept, grouping validates
    return issubclass(manager_cls, FullAttentionManager)


def _partition_hisparse_specs(
    specs: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split sparse specs into the source (GQA/MLA) and indexer groups."""
    if not all(_is_sparse_spec(spec) for spec in specs.values()):
        raise ValueError("HiSparse requires sparse attention cache specs.")
    source_specs: dict[str, Any] = {}
    indexer_specs: dict[str, Any] = {}
    for name, spec in specs.items():
        role = getattr(spec, "cache_role", None)
        if _role_is(role, "SPARSE"):
            source_specs[name] = spec
        elif _role_is(role, "INDEXER"):
            indexer_specs[name] = spec
    if not source_specs or not indexer_specs:
        raise ValueError("HiSparse requires sparse attention and indexer cache specs.")
    return source_specs, indexer_specs


def _role_is(role: Any, name: str) -> bool:
    """Compare a role enum without importing the upstream enum class."""
    return getattr(role, "name", None) == name or str(getattr(role, "value", "")) == name.lower()


def get_hisparse_host_pool_bytes(vllm_config: Any) -> int:
    """Configured host pool size in bytes (``host_pool_gib`` from KV transfer)."""
    host_pool_gib = compat.hisparse_host_pool_gib(
        getattr(vllm_config, "kv_transfer_config", None)
    )
    if host_pool_gib is None:
        raise ValueError("HiSparse requires HiSparseConnector with host_pool_gib")
    return int(host_pool_gib * GiB_bytes)


def use_shared_hisparse_host_pool(vllm_config: Any) -> bool:
    """Whether replicated MLA host KV can share one local mmap.

    HCU has no host-registration ranges in the deployed torch/DTK stack, so the
    platform backend reports ``supports_shared_host_pool=False`` and this returns
    False regardless of the parallelism layout (host memory is per TP rank).
    """
    # HCU has no host registration ranges -> compat returns None -> False.
    if compat.host_registration_ranges() is None:
        return False
    return _parallel_single_node_tp(vllm_config)


def _parallel_single_node_tp(vllm_config: Any) -> bool:
    parallel = getattr(vllm_config, "parallel_config", None)
    if parallel is None:
        return False
    return (
        getattr(parallel, "tensor_parallel_size", 1) > 1
        and getattr(parallel, "pipeline_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(parallel, "nnodes_within_dp", 1) == 1
    )


def get_hisparse_host_block_stride(
    page_size_bytes: int, *, use_shared_host_pool: bool
) -> int:
    """Host block stride: page-aligned when shared, exact page size otherwise."""
    if page_size_bytes <= 0:
        raise ValueError("page_size_bytes must be positive")
    if use_shared_host_pool:
        alignment = SHARED_HOST_BLOCK_ALIGNMENT
        return -(-page_size_bytes // alignment) * alignment
    return page_size_bytes


def gqa_source_specs(source_group: KVCacheGroup) -> list[Any]:
    """Source specs that are not MLA (GQA layers replicate per TP rank)."""
    return [
        spec
        for spec in source_group.kv_cache_specs.values()
        if not is_mla_spec(spec)
    ]


def logical_host_block_bytes(
    vllm_config: Any, source_group: KVCacheGroup, host_block_stride: int
) -> int:
    """Bytes one request-side host block logically covers."""
    gqa_specs = gqa_source_specs(source_group)
    if not gqa_specs:
        return host_block_stride
    total_num_kv_heads = vllm_config.model_config.get_total_num_kv_heads()
    return sum(
        getattr(spec, "num_states", 1) * total_num_kv_heads * spec.state_content_size_bytes
        for spec in gqa_specs
    )


def min_host_blocks(vllm_config: Any, gpu_block_size: int) -> int:
    """Host blocks a single max_model_len request needs (+ null block + CoW tail)."""
    return -(-int(vllm_config.model_config.max_model_len) // int(gpu_block_size)) + 2


def size_host_pool(
    vllm_config: Any,
    source_group: KVCacheGroup,
    host_budget: int,
) -> HostPoolSizing:
    """Size the HiSparse host pool for *source_group* (upstream ``create_hisparse_layout`` core)."""
    if host_budget <= 0:
        raise ValueError("HiSparse host budget must be positive")
    shared_host_pool = not gqa_source_specs(source_group) and use_shared_hisparse_host_pool(
        vllm_config
    )
    host_block_stride = get_hisparse_host_block_stride(
        source_group.page_size_bytes, use_shared_host_pool=shared_host_pool
    )
    logical_block_bytes = logical_host_block_bytes(
        vllm_config, source_group, host_block_stride
    )
    if logical_block_bytes <= 0:
        raise ValueError("HiSparse host block size resolved to zero bytes")
    host_num_blocks = host_budget // logical_block_bytes
    if host_num_blocks <= 0:
        raise ValueError("HiSparse has no allocatable host blocks.")
    required = min_host_blocks(vllm_config, source_group.block_size)
    if host_num_blocks < required:
        raise ValueError(
            f"HiSparse host pool holds {host_num_blocks * source_group.block_size} tokens "
            f"but max_model_len needs {required * source_group.block_size}; "
            f"increase host_pool_gib to at least "
            f"{math.ceil(required * logical_block_bytes * 100 / GiB_bytes) / 100:.2f}."
        )
    return HostPoolSizing(
        host_num_blocks=host_num_blocks,
        host_block_stride=host_block_stride,
        shared_host_pool=shared_host_pool,
        logical_block_bytes=logical_block_bytes,
    )


def create_hisparse_layout(
    vllm_config: Any,
    groups: list[KVCacheGroup],
    host_budget: int,
) -> HiSparseLayout:
    """Size the host pool for groups laid out by ``get_hisparse_kv_cache_groups``.

    Ported from upstream; only the host-pool sizing is implemented because the
    group assembly needs wheel planning APIs (see module docstring).
    """
    host_groups = [group for group in groups if group.host_resident]
    if len(host_groups) != 1:
        raise ValueError(
            f"HiSparse layout needs exactly one host-resident source group, got {len(host_groups)}"
        )
    source_group = host_groups[0]
    sizing = size_host_pool(vllm_config, source_group, host_budget)
    return HiSparseLayout(
        source_group=source_group,
        device_groups=[group for group in groups if not group.host_resident],
        host_num_blocks=sizing.host_num_blocks,
        host_block_stride=sizing.host_block_stride,
        shared_host_pool=sizing.shared_host_pool,
    )


def get_hisparse_kv_cache_groups(*args: Any, **kwargs: Any) -> Any:
    """Group assembly (P1-remainder): needs wheel kv_cache_planning + managers."""
    raise HisparseLayoutUnavailable(
        "get_hisparse_kv_cache_groups needs vllm.v1.core.kv_cache_planning."
        "get_kv_cache_groups/_pool_bytes_per_block plus HiSparse{Source,Hot,Resident}"
        "Manager; all are absent from the 0.28.1 wheel (see MIGRATION §11)."
    )


def get_hisparse_page_layer_configs(*args: Any, **kwargs: Any) -> Any:
    """Resident/hot page layer configs (P1-remainder): needs ResolvedHiSparseConfig."""
    raise HisparseLayoutUnavailable(
        "get_hisparse_page_layer_configs needs runtime.ResolvedHiSparseConfig and the"
        " HiSparse manager configs; ported together with the manager lease layer."
    )


def get_hisparse_kv_cache_config(*args: Any, **kwargs: Any) -> Any:
    """Full KVCacheConfig assembly (P2/P3): needs wheel planning + host allocation."""
    raise HisparseLayoutUnavailable(
        "get_hisparse_kv_cache_config needs wheel kv_cache_planning and host-pool"
        " allocation; P2 work (see MIGRATION §11/§12)."
    )


__all__ = [
    "HISPARSE_HOT_SUFFIX",
    "HISPARSE_RESIDENT_SUFFIX",
    "INDEXER_PAGE_ALIGNMENT",
    "HisparseLayoutUnavailable",
    "HostPoolSizing",
    "get_hisparse_source_layers",
    "get_hisparse_host_pool_bytes",
    "use_shared_hisparse_host_pool",
    "get_hisparse_host_block_stride",
    "logical_host_block_bytes",
    "min_host_blocks",
    "size_host_pool",
    "create_hisparse_layout",
    "gqa_source_specs",
]
