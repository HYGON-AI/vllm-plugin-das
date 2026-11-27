# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse cache-manager policies (P1-remainder, CPU-only).

Why this module exists
----------------------
Upstream defines three managers in ``vllm/v1/core/single_type_kv_cache_manager.py``
(vLLM main: ``HiSparseSourceManager`` 2821-2980, ``HiSparseHotManager``
3018-3143, ``HiSparseResidentManager`` 3144-3386).  They subclass the wheel's
``SingleTypeKVCacheManager`` and share its ``KVCacheGroup`` / ``ManagerConfig`` /
``Params`` trio -- none of which the deployed 0.28.1 wheel provides (see
MIGRATION §11/§12).  Faking those wheel classes would silently diverge from the
engine's allocator, so this module captures the *policy* the three managers
enforce instead:

* a uniform interface for the layout/binding ports
  (``max_allocated_blocks_per_request``, ``steady_state_blocks``,
  ``prefix_cacheable``, ``block_table_token_alignment``);
* the three tiers' numbers, taken from the upstream sources:
  - source (host tier): every computed page gets a host block, prefix-cacheable,
    retains longer hits than the device groups;
  - hot (device): bounded by ``cdiv(device_buffer_size, block_size)`` blocks per
    request and never prefix-cacheable;
  - resident (device): admission needs a whole request's pages, but steady state
    only keeps ``ACTIVE_TAIL_PAGES`` of them resident (that is exactly the
    ``min(required, ACTIVE_TAIL_PAGES)`` term in upstream
    ``get_hisparse_steady_state_concurrency``).

Wiring these policies into the wheel manager classes is the remaining P1 step and
needs the wheel's ``Params``/block-table interface; everything here is pure
arithmetic and CPU-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import ACTIVE_TAIL_PAGES

#: Block tables are padded to this token alignment unless a manager overrides it.
DEFAULT_BLOCK_TABLE_TOKEN_ALIGNMENT = 128


def cdiv(a: int, b: int) -> int:
    """Ceiling division (upstream ``vllm.utils.math_utils.cdiv``)."""
    if b <= 0:
        raise ValueError("cdiv divisor must be positive")
    return -(-int(a) // int(b))


def _check_positive(name: str, value: int, *, allow_zero: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class SourceManagerPolicy:
    """Host tier: one host block per computed page, publishes when durable."""

    block_table_token_alignment: int = DEFAULT_BLOCK_TABLE_TOKEN_ALIGNMENT
    name: str = "hisparse_source"
    prefix_cacheable: bool = True
    retains_longer_hit: bool = True
    params: None = None

    def __post_init__(self) -> None:
        _check_positive("block_table_token_alignment", self.block_table_token_alignment)

    def max_allocated_blocks_per_request(self, max_model_len: int, block_size: int) -> int:
        """Every computed page needs a host block that can back it."""
        _check_positive("max_model_len", max_model_len)
        _check_positive("block_size", block_size)
        return cdiv(max_model_len, block_size)

    def steady_state_blocks(self, max_model_len: int, block_size: int) -> int:
        return self.max_allocated_blocks_per_request(max_model_len, block_size)


@dataclass(frozen=True, slots=True)
class HotManagerPolicy:
    """Device hot region, allocated only after a request acquires host history."""

    blocks_per_request: int
    block_table_token_alignment: int = 1
    name: str = "hisparse_hot"
    prefix_cacheable: bool = False
    retains_longer_hit: bool = False
    params: None = None

    def __post_init__(self) -> None:
        _check_positive("blocks_per_request", self.blocks_per_request)
        _check_positive("block_table_token_alignment", self.block_table_token_alignment)

    @classmethod
    def from_device_buffer(cls, device_buffer_size: int, block_size: int) -> "HotManagerPolicy":
        """Upstream ``HiSparseHotManager.config(blocks_per_request=cdiv(buffer, block))``."""
        _check_positive("device_buffer_size", device_buffer_size)
        _check_positive("block_size", block_size)
        return cls(blocks_per_request=cdiv(device_buffer_size, block_size))

    def max_allocated_blocks_per_request(self, max_model_len: int, block_size: int) -> int:
        del max_model_len, block_size  # the hot region is sized once, not per request
        return self.blocks_per_request

    def steady_state_blocks(self, max_model_len: int, block_size: int) -> int:
        return self.blocks_per_request


@dataclass(frozen=True, slots=True)
class ResidentManagerPolicy:
    """Device resident region; only the active tail stays resident in steady state."""

    active_tail_pages: int = ACTIVE_TAIL_PAGES
    block_table_token_alignment: int = 1
    name: str = "hisparse_resident"
    prefix_cacheable: bool = False
    retains_longer_hit: bool = False
    params: None = None

    def __post_init__(self) -> None:
        _check_positive("active_tail_pages", self.active_tail_pages)
        _check_positive("block_table_token_alignment", self.block_table_token_alignment)

    def max_allocated_blocks_per_request(self, max_model_len: int, block_size: int) -> int:
        _check_positive("max_model_len", max_model_len)
        _check_positive("block_size", block_size)
        return cdiv(max_model_len, block_size)

    def steady_state_blocks(self, max_model_len: int, block_size: int) -> int:
        """Upstream ``min(required, ACTIVE_TAIL_PAGES)`` in steady state."""
        return min(
            self.max_allocated_blocks_per_request(max_model_len, block_size),
            self.active_tail_pages,
        )


#: Policies in layout order (host source first, then device tiers).
POLICY_TIERS = ("source", "hot", "resident")


def build_page_manager_policies(
    device_buffer_size: int, block_size: int
) -> dict[str, object]:
    """The resident/hot policies derived from one sparse source layer config."""
    return {
        "resident": ResidentManagerPolicy(),
        "hot": HotManagerPolicy.from_device_buffer(device_buffer_size, block_size),
    }


def max_allocated_blocks_per_request(
    policy: object, max_model_len: int, block_size: int
) -> int:
    """Uniform call sites for the three policy classes (duck-typed)."""
    fn = getattr(policy, "max_allocated_blocks_per_request", None)
    if not callable(fn):
        raise TypeError(f"{type(policy).__name__} is not a HiSparse manager policy")
    return int(fn(max_model_len, block_size))


__all__ = [
    "ACTIVE_TAIL_PAGES",
    "DEFAULT_BLOCK_TABLE_TOKEN_ALIGNMENT",
    "POLICY_TIERS",
    "SourceManagerPolicy",
    "HotManagerPolicy",
    "ResidentManagerPolicy",
    "build_page_manager_policies",
    "max_allocated_blocks_per_request",
    "cdiv",
]
