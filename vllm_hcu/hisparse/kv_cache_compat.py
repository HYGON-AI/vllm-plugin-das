# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""KV-cache layout primitives the HiSparse port needs but the wheel lacks.

Why
---
Upstream `vllm/v1/hisparse/layout.py` (vLLM main, 484 L, vendored under
`TASK-001/reference/upstream_hisparse/`) is written against a newer KV-cache
interface than the deployed 0.28.1 wheel provides.  Probing the wheel
(`vllm/v1/kv_cache_interface.py`, 53 KB) shows:

    present : KVCacheSpec, AttentionSpec, FullAttentionSpec, MLAAttentionSpec,
              compute_layout_strides, KVCacheTensor, KVCacheGroupSpec,
              KVCacheConfig
    missing : KVCacheLayout, SparseCacheRole, KVCacheGroupRole,
              KVCacheGroup, KVCacheLayerConfig, ManagerConfig,
              HiSparsePageSpec, HiSparseHotPageSpec

so `layout.py` cannot be imported as-is.  This module vendors the *pure*
primitives (enums, page specs, group arithmetic, layout math) with import-first
reuse where the wheel already has them.  Nothing here touches CUDA or the
engine; everything is CPU-testable.

What is deliberately NOT provided (and why)
------------------------------------------
`ManagerConfig`, `KVCacheLayerConfig.manager_cls`-driven methods
(`max_allocated_blocks_per_request`, `block_table_width`, ...) depend on the
wheel's manager registry (`SingleTypeKVCacheManager.Params`,
`block_table_token_alignment`).  Those are P1-remainder work: the group keeps the
opaque `manager_config` object and raises `NotImplementedError` with a pointer
instead of guessing formulas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

try:  # vLLM main already has it; 0.28.1 may not.
    from vllm.v1.kv_cache_layout import KVCacheLayout  # type: ignore
except Exception:  # pragma: no cover - exercised only on the 0.28.1 wheel

    class KVCacheLayout(Enum):  # type: ignore[no-redef]
        """Physical layout descriptor for a KV cache group (vendored).

        The logical shape is always ``[L, B, H, N, <content>]``; each member's
        value is the stride permutation mapping logical axes to physical order
        (vLLM RFC #42082).
        """

        LBHNC = (0, 1, 2, 3, 4)
        LBNHC = (0, 1, 3, 2, 4)
        LHBNC = (0, 2, 1, 3, 4)
        BLHNC = (1, 0, 2, 3, 4)
        BLNHC = (1, 0, 3, 2, 4)
        BHLNC = (1, 2, 0, 3, 4)

        @property
        def stride_order(self) -> tuple[int, ...]:
            return self.value

        @property
        def layer_view_order(self) -> tuple[int, ...]:
            return tuple(i - 1 for i in self.value if i != 0)

        @property
        def is_layer_compact(self) -> bool:
            return self.value[0] == 0

        @property
        def is_block_contiguous(self) -> bool:
            return self.value[-3:] == (2, 3, 4)

        @property
        def is_block_compact(self) -> bool:
            return set(self.value[:2]) == {0, 1}

        @property
        def is_block_outermost(self) -> bool:
            return self.value[0] == 1


_DIM_L, _DIM_B, _DIM_H, _DIM_N, _DIM_C = 0, 1, 2, 3, 4


class SparseCacheRole(str, Enum):
    """Role of a layer's cache inside a sparse-attention index group."""

    SPARSE = "sparse"
    INDEXER = "indexer"


class KVCacheGroupRole(str, Enum):
    """Allocation role of a KV-cache group."""

    DEFAULT = "default"
    HISPARSE_INDEXER = "hisparse_indexer"


@dataclass(frozen=True, kw_only=True)
class HiSparsePageSpec:
    """Raw pages HiSparse lays out itself (hot and GPU-resident caches).

    Mirrors upstream ``HiSparsePageSpec``: the page is a plain byte buffer whose
    size HiSparse decides, so the generic per-layer view machinery is skipped.
    """

    block_size: int
    page_size: int

    @property
    def page_size_bytes(self) -> int:
        return self.page_size

    @property
    def has_layer_views(self) -> bool:
        return False

    @property
    def uses_slot_mapping(self) -> bool:
        return True

    def get_block_stride_alignment(self) -> int:
        return 1

    def copy_with_new_block_size(self, block_size: int) -> "HiSparsePageSpec":
        return HiSparsePageSpec(block_size=block_size, page_size=self.page_size)


@dataclass(frozen=True, kw_only=True)
class HiSparseHotPageSpec(HiSparsePageSpec):
    """Hot-cache pages, which kernels read as flat rows."""

    def get_block_stride_alignment(self) -> int:
        row_bytes = self.page_size // self.block_size
        return row_bytes


@dataclass(slots=True)
class KVCacheTensor:
    """Placement of a set of same-shaped layers in one KV-cache allocation.

    Vendor of upstream ``KVCacheTensor``; byte offsets only, no tensors.
    """

    size: int
    layers: list[str]
    layer_stride: int
    block_stride: int
    offset: int = 0
    host_resident: bool = False

    def __post_init__(self) -> None:
        if self.size <= 0 or self.layer_stride <= 0 or self.block_stride <= 0:
            raise ValueError("KVCacheTensor sizes/strides must be positive")
        if self.offset < 0:
            raise ValueError("KVCacheTensor offset must be non-negative")


@dataclass(frozen=True, slots=True)
class KVCacheLayerConfig:
    """What one layer needs from the KV cache (vendored, manager opaque)."""

    manager_config: Any
    spec: Any
    is_draft: bool = field(default=False, kw_only=True, compare=False)

    @property
    def manager_cls(self) -> Any:
        return getattr(self.manager_config, "manager_cls", None)


@dataclass(slots=True)
class KVCacheGroup:
    """Layers sharing one block table (vendored subset of the upstream class).

    Pure parts (``page_size_bytes``, ``from_layers``, ``layer_names``,
    ``distinct_specs``) work on the wheel; manager-driven parts raise a pointer
    instead of guessing allocation formulas.
    """

    kv_cache_specs: dict[str, Any]
    manager_config: Any
    block_size: int
    dcp_sharded: bool = False
    host_resident: bool = False
    enable_kv_transfer: bool = True
    role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT
    unprojected_specs: tuple[Any, ...] = field(default=(), compare=False)

    @classmethod
    def from_layers(
        cls,
        layer_configs: Mapping[str, KVCacheLayerConfig],
        **kwargs: Any,
    ) -> "KVCacheGroup":
        if not layer_configs:
            raise ValueError("A KV-cache group needs at least one layer")
        first = next(iter(layer_configs.values()))
        for layer in layer_configs.values():
            if (
                layer.manager_config != first.manager_config
                or layer.spec.block_size != first.spec.block_size
                or getattr(layer.spec, "dcp_sharded", False)
                != getattr(first.spec, "dcp_sharded", False)
            ):
                raise ValueError(
                    "Layers in a KV cache group must share a manager policy "
                    "and block size."
                )
        return cls(
            {name: lc.spec for name, lc in layer_configs.items()},
            first.manager_config,
            first.spec.block_size,
            getattr(first.spec, "dcp_sharded", False),
            **kwargs,
        )

    @property
    def layer_names(self) -> list[str]:
        return list(self.kv_cache_specs)

    @property
    def distinct_specs(self) -> tuple[Any, ...]:
        return self.unprojected_specs or tuple(dict.fromkeys(self.kv_cache_specs.values()))

    @property
    def page_size_bytes(self) -> int:
        return sum(spec.page_size_bytes for spec in self.kv_cache_specs.values())

    def _manager_required(self, what: str) -> None:
        raise NotImplementedError(
            f"HiSparse {what} needs the wheel manager registry "
            "(SingleTypeKVCacheManager.Params); ported in P1-remainder."
        )

    def max_allocated_blocks_per_request(self, vllm_config: Any) -> int:
        self._manager_required("group.max_allocated_blocks_per_request")

    def max_memory_usage_bytes(self, vllm_config: Any) -> int:
        self._manager_required("group.max_memory_usage_bytes")

    def max_num_blocks_per_req(self, vllm_config: Any, max_len: int | None = None) -> int:
        self._manager_required("group.max_num_blocks_per_req")

    def block_table_width(self, vllm_config: Any, max_len: int) -> int:
        return get_block_table_width(
            self.max_num_blocks_per_req(vllm_config, max_len), self.block_size
        )


@dataclass(frozen=True, slots=True)
class HiSparseLayout:
    """Result of laying out the HiSparse groups (vendored)."""

    source_group: KVCacheGroup
    device_groups: list[KVCacheGroup]
    host_num_blocks: int
    host_block_stride: int
    shared_host_pool: bool


def is_mla_spec(spec: Any) -> bool:
    """Whether a cache spec stores MLA latents (no separate V).

    A duck-typed ``is_mla`` flag wins (the hisparse shims and CPU tests use plain
    objects); otherwise ask the wheel's class hierarchy, which is what real
    engine specs go through.
    """
    flag = getattr(spec, "is_mla", None)
    if flag is not None:
        return bool(flag)
    try:
        from vllm.v1.kv_cache_interface import MLAAttentionSpec  # type: ignore

        return isinstance(spec, MLAAttentionSpec)
    except Exception:
        return False


def _is_sparse_spec(spec: Any) -> bool:
    """Whether a spec participates in a sparse index group."""
    return getattr(spec, "cache_role", None) is not None


def get_block_table_width(
    max_num_blocks: int,
    block_size: int,
    *,
    token_alignment: int | None = 128,
) -> int:
    """Pad a block-table width up to ``token_alignment`` tokens (upstream math)."""
    if token_alignment is not None:
        if token_alignment <= 0:
            raise ValueError("token_alignment must be positive")
        block_alignment = token_alignment // math.gcd(token_alignment, block_size)
        max_num_blocks = -(-max_num_blocks // block_alignment) * block_alignment
    return max_num_blocks


def compute_layer_kv_cache_shape_bytes(
    spec: Any,
    num_blocks: int,
    kernel_block_size: int | None = None,
) -> tuple[int, ...]:
    """4D logical shape ``(B, H, N, C)`` of one layer's cache, C in bytes."""
    bs = kernel_block_size if kernel_block_size is not None else spec.block_size
    if spec.block_size % bs != 0:
        raise ValueError(
            f"Kernel block size {bs} must divide KV cache block size {spec.block_size}."
        )
    blocks_per_page = spec.block_size // bs
    num_states = (
        spec.get_num_kernel_states(bs)
        if hasattr(spec, "get_num_kernel_states")
        else 1
    )
    return (
        num_blocks * blocks_per_page,
        spec.num_heads,
        num_states,
        spec.state_content_size_bytes,
    )


def compute_layout_strides(
    spec: Any,
    num_blocks: int,
    num_layers: int,
    layout: KVCacheLayout,
    kernel_block_size: int | None = None,
    fixed_strides: tuple[int | None, ...] = (None,) * 5,
) -> tuple[int, ...]:
    """Byte strides in logical ``[L, B, H, N, C]`` axis order (upstream math)."""
    if len(fixed_strides) != 5:
        raise ValueError("fixed_strides must have 5 entries")
    if any(s is not None and s <= 0 for s in fixed_strides):
        raise ValueError("fixed strides must be positive when given")
    shape = (
        num_layers,
        *compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size),
    )
    strides = [0] * 5
    current = 1
    order = layout.stride_order
    for physical_idx, dim in reversed(tuple(enumerate(order))):
        del physical_idx
        strides[dim] = fixed_strides[dim] or current
        current = strides[dim] * shape[dim]
    return tuple(strides)


__all__ = [
    "KVCacheLayout",
    "SparseCacheRole",
    "KVCacheGroupRole",
    "HiSparsePageSpec",
    "HiSparseHotPageSpec",
    "KVCacheTensor",
    "KVCacheLayerConfig",
    "KVCacheGroup",
    "HiSparseLayout",
    "get_block_table_width",
    "compute_layer_kv_cache_shape_bytes",
    "compute_layout_strides",
    "is_mla_spec",
]
