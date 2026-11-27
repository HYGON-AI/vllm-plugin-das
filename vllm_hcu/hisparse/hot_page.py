# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse hot-page KV cache spec + manager scaffold (P1 of the migration).

Upstream HiSparse adds three KV cache managers (source/hot/resident) and a
``HiSparseHotPageSpec``.  The vendor 0.28.1 wheel already routes manager
selection through :class:`KVCacheSpecRegistry`, so a plugin can register its
own spec + manager without touching ``get_manager_for_kv_cache_spec``.

What this scaffold does today (CPU-testable):

* ``HiSparseHotPageSpec`` - a host-page sized KV cache spec (device memory
  accounting stays zero because the pages live in the pinned host pool);
* ``HiSparseHotManager`` - a placeholder manager registered in the wheel's
  registry with conservative prefix-cache behaviour (no device prefix hits);
* :func:`register_hot_page_spec` - idempotent registration helper.

What is deliberately still missing (next phase, needs the coordinator/worker
port): device lease allocation for hot pages, residency transitions,
``max_admission_blocks_per_request`` recycling, and the write-back/restore
data plane.  Those raise or are documented instead of being silently wrong.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import KVCacheSpec, KVCacheSpecRegistry

if TYPE_CHECKING:  # pragma: no cover - type-only imports
    from vllm.config import VllmConfig


@dataclass(frozen=True)
class HiSparseHotPageSpec(KVCacheSpec):
    """One logical host page of a HiSparse hot cache group.

    Mirrors the upstream ``HiSparseHotPageSpec`` fields that the layout code
    passes: ``block_size`` (GPU blocks per logical page), ``page_bytes`` and
    ``block_stride_alignment``.
    """

    page_bytes: int = 0
    head_count: int = 1
    block_stride_alignment: int = 1

    @property
    def prefix_cacheable(self) -> bool:
        # Hot pages are managed by the HiSparse coordinator, not prefix caching.
        return False

    @property
    def num_heads(self) -> int:
        return self.head_count

    @property
    def tokens_per_state(self) -> int:
        # One logical page covers exactly one GPU block worth of tokens.
        return self.block_size

    @property
    def state_content_size_bytes(self) -> int:
        return self.page_bytes

    @property
    def page_size_bytes(self) -> int:
        return self.page_bytes

    def max_memory_usage_bytes(self, vllm_config: "VllmConfig") -> int:
        # Hot pages live in the pinned host pool: no device KV budget.
        return 0

    def copy_with_new_block_size(self, block_size: int) -> "HiSparseHotPageSpec":
        return dataclasses.replace(self, block_size=block_size)


class HiSparseHotManager(SingleTypeKVCacheManager):
    """Registry entry for :class:`HiSparseHotPageSpec`.

    The real hot manager (upstream) leases device blocks from HMA and drives
    residency transitions through the coordinator.  Until that port lands this
    manager is intentionally inert: it exposes the two abstract lookup methods
    with conservative answers and raises for allocation paths, so a serve that
    accidentally configures hot pages fails loudly instead of corrupting the
    block pool.
    """

    supports_fine_grained_hash_lookup: ClassVar[bool] = False

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: Any,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: Any,
        block_size: int,
        manager_config: Any = None,
        alignment_tokens: int = 1,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[Any], ...], int]:
        # Hot pages are only addressable through the coordinator, so a device
        # prefix-cache lookup always misses.
        return (tuple([] for _ in kv_cache_group_ids), 0)

    def get_num_common_prefix_blocks(self, running_request_ids: Any) -> list[int]:
        return []

    def allocate_new_blocks(self, request_id: str, num_tokens: int, *args, **kwargs):
        raise NotImplementedError(
            "HiSparse hot-page device leases need the coordinator/HMA port; "
            "allocate via the resident manager until then."
        )


_REGISTERED = False


def register_hot_page_spec() -> None:
    """Register the hot-page spec + manager in the wheel's spec registry."""
    global _REGISTERED
    if _REGISTERED:
        return
    # The wheel's registry is lazily populated on first use; trigger the
    # built-in registration first so our entry is not dropped by the rebuild.
    KVCacheSpecRegistry._ensure_registered()
    KVCacheSpecRegistry.register(HiSparseHotPageSpec, HiSparseHotManager)
    assert KVCacheSpecRegistry.get_manager_class(HiSparseHotPageSpec(block_size=1)) is not None
    _REGISTERED = True


def is_registered() -> bool:
    return KVCacheSpecRegistry.get_manager_class(HiSparseHotPageSpec(block_size=1)) is not None
