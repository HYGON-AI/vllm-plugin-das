# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shims that let upstream HiSparse managers run on the vendor 0.28.1 wheel.

Upstream ``HiSparse{Source,Hot,Resident}Manager`` are written against three
helpers that do not exist in the 0.28.1 wheel:

* ``KVCacheGroup``  - the runtime group object passed to every manager;
* ``ManagerConfig`` - per-manager config container with ``params``;
* ``SingleTypeKVCacheManager.Params`` - typed per-spec parameters.

The wheel does have ``KVCacheGroupSpec`` (layer names + spec + eagle/transfer
flags) and the plain manager constructor, so this module provides minimal
stand-ins and an adapter that turns a group spec into the keyword arguments the
wheel's manager factory passes.  The shims are deliberately data-only: they do
not guess host/device sizing (that needs the wheel's host pool sizer) and raise
instead of returning a wrong number.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheSpec

if TYPE_CHECKING:  # pragma: no cover - type-only imports
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class HiSparseManagerParams:
    """Stand-in for ``SingleTypeKVCacheManager.Params``."""

    block_size: int
    page_bytes: int = 0
    head_count: int = 1

    @classmethod
    def from_spec(cls, spec: KVCacheSpec) -> "HiSparseManagerParams":
        return cls(
            block_size=int(getattr(spec, "block_size", 0)),
            page_bytes=int(getattr(spec, "page_bytes", 0)),
            head_count=int(getattr(spec, "head_count", 1)),
        )


@dataclass(frozen=True)
class HiSparseManagerConfig:
    """Stand-in for upstream ``ManagerConfig`` (params + group identity)."""

    params: HiSparseManagerParams
    layer_names: tuple[str, ...] = ()
    is_eagle_group: bool = False
    enable_kv_transfer: bool = True

    @classmethod
    def from_group(cls, group: "HiSparseCacheGroup") -> "HiSparseManagerConfig":
        return cls(
            params=HiSparseManagerParams.from_spec(group.kv_cache_spec),
            layer_names=group.layer_names,
            is_eagle_group=group.is_eagle_group,
            enable_kv_transfer=group.enable_kv_transfer,
        )


@dataclass(frozen=True)
class HiSparseCacheGroup:
    """Stand-in for upstream ``KVCacheGroup`` (one runtime cache group)."""

    layer_names: tuple[str, ...]
    kv_cache_spec: KVCacheSpec
    is_eagle_group: bool = False
    enable_kv_transfer: bool = True
    #: HiSparse-specific: this group's pages are read from host, not device.
    host_resident: bool = False
    #: Manager class the wheel's registry resolves for ``kv_cache_spec``.
    manager_cls: type | None = field(default=None, compare=False)

    @classmethod
    def from_group_spec(
        cls,
        group_spec: KVCacheGroupSpec,
        *,
        host_resident: bool = False,
        manager_cls: type | None = None,
    ) -> "HiSparseCacheGroup":
        return cls(
            layer_names=tuple(group_spec.layer_names),
            kv_cache_spec=group_spec.kv_cache_spec,
            is_eagle_group=bool(getattr(group_spec, "is_eagle_group", False)),
            enable_kv_transfer=bool(
                getattr(group_spec, "enable_kv_transfer", True)
            ),
            host_resident=host_resident,
            manager_cls=manager_cls,
        )

    def max_allocated_blocks_per_request(self, vllm_config: "VllmConfig") -> int:
        """Per-request block footprint used by the steady-state sizer.

        The wheel computes this from its host-pool sizer; until that hook is
        ported we refuse to return a number rather than mis-sizing the host
        pool.
        """
        raise NotImplementedError(
            "HiSparse steady-state sizing needs the wheel host-pool sizer; "
            "use compat.hisparse_host_pool_bytes() for the host budget and the "
            "resident group sizer for the device footprint."
        )

    def manager_config(self) -> HiSparseManagerConfig:
        return HiSparseManagerConfig.from_group(self)


def manager_ctor_kwargs(
    group: HiSparseCacheGroup,
    *,
    block_pool: Any,
    kv_cache_group_id: int,
    scheduler_block_size: int,
    enable_caching: bool = False,
) -> dict[str, Any]:
    """Keyword arguments the wheel's manager factory passes to a manager."""
    return {
        "block_pool": block_pool,
        "enable_caching": enable_caching,
        "kv_cache_group_id": kv_cache_group_id,
        "scheduler_block_size": scheduler_block_size,
    }


def build_manager(
    group: HiSparseCacheGroup,
    *,
    block_pool: Any,
    kv_cache_group_id: int = 0,
    scheduler_block_size: int | None = None,
    enable_caching: bool = False,
) -> Any:
    """Instantiate the manager registered for ``group`` (hot-page scaffold)."""
    if group.manager_cls is None:
        raise ValueError("group.manager_cls is not set")
    return group.manager_cls(
        group.kv_cache_spec,
        **manager_ctor_kwargs(
            group,
            block_pool=block_pool,
            kv_cache_group_id=kv_cache_group_id,
            scheduler_block_size=scheduler_block_size or group.kv_cache_spec.block_size,
            enable_caching=enable_caching,
        ),
    )


def shim_group_spec_fields(group_spec: KVCacheGroupSpec) -> dict[str, Any]:
    """Debug helper: expose the wheel group-spec fields as plain data."""
    return {
        name: getattr(group_spec, name)
        for name in dataclasses.asdict(group_spec).keys()
    }
