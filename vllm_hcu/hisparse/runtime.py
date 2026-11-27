# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse runtime helpers, CPU-testable slice (P2 start).

Provenance: adapted from ``vllm/v1/hisparse/runtime.py`` at vLLM main (1349 L,
snapshot in ``TASK-001/reference/upstream_hisparse/runtime.py``).

Ported here (pure arithmetic / CPU tensors, unit-tested):
  * decode/prefetch batch predicates
  * ``max_swap_rows`` from the scheduler config
  * ``PagedCacheView.bind`` (as-strided paged cache views)
  * ``ResolvedHiSparseConfig`` (device buffer sizing + int16 slot limit + block
    alignment warning)
  * ``check_hisparse_host_memory`` / ``allocate_pinned_host_pool``
  * ``HiSparseHostPool`` (per-rank path) with get/drop lifecycle
  * prefill staging plan builders (``hisparse_prefill_staging_remap``,
    ``hisparse_staging_block_capacity``, ``build_hisparse_prefill_staging_plan``)

Deferred to P2/P3 with explicit pointers: ``HiSparseRuntime``, ``HiSparseIndexGroup``,
``HiSparseCacheHandle``, ``HiSparseSlotInvalidator``, shared-host-pool region and
the Triton residency kernels.

HCU-specific adaptation (documented, not hidden): the stack has no host page-lock
registration, so a requested pin degrades to pageable memory with
``pinned=False`` on the pool; async copy semantics then depend on the connector
(P3) and must be re-validated on hardware.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

from . import compat

logger = logging.getLogger(__name__)

# trtllm-gen sparse MLA reads up to ~250 rows from the start of its KV cache
# whatever the cache's size (upstream comment).
MIN_STAGED_PREFILL_KV_ROWS = 256
HOST_PAGE_SIZE = 4096


# ---------------------------------------------------------------------------
# batch predicates / scheduler sizing
# ---------------------------------------------------------------------------
def is_hisparse_decode_batch(attn_metadata: Any | None) -> bool:
    """A pure decode batch: one query row per request, no prefills."""
    return (
        attn_metadata is not None
        and getattr(attn_metadata, "num_decode_tokens", -1)
        == getattr(attn_metadata, "num_actual_tokens", -2)
        and getattr(attn_metadata, "max_query_len", 0) == 1
        and getattr(attn_metadata, "num_reqs", -1)
        == getattr(attn_metadata, "num_actual_tokens", -2)
    )


def is_hisparse_group_prefetch_batch(attn_metadata: Any | None, max_rows: int) -> bool:
    """Prefetch historical KV for a pure decode batch, including verification."""
    if attn_metadata is None:
        return False
    num_actual = getattr(attn_metadata, "num_actual_tokens", 0)
    num_decode = getattr(attn_metadata, "num_decode_tokens", -1)
    num_reqs = getattr(attn_metadata, "num_reqs", 0)
    max_query_len = getattr(attn_metadata, "max_query_len", 0)
    return (
        0 < num_actual <= max_rows
        and num_decode == num_actual
        and 0 < num_reqs <= num_actual
        and 0 < max_query_len <= max_rows
    )


def max_swap_rows(vllm_config: Any) -> int:
    """Upper bound on rows a single decode step can import from the host."""
    max_query_len = compat.max_decode_query_len(
        getattr(vllm_config, "attention_config", None) or vllm_config
    )
    scheduler = vllm_config.scheduler_config
    return min(
        int(scheduler.max_num_batched_tokens),
        int(scheduler.max_num_seqs) * int(max_query_len),
    )


# ---------------------------------------------------------------------------
# paged cache views
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PagedCacheView:
    cache: torch.Tensor
    attention_cache: torch.Tensor
    block_size: int
    attention_block_stride: int

    @classmethod
    def bind(
        cls,
        raw_tensor: torch.Tensor,
        *,
        dtype: torch.dtype,
        row_width: int,
        byte_offset: int,
        block_stride: int,
        num_blocks: int,
        block_size: int,
    ) -> "PagedCacheView":
        itemsize = dtype.itemsize
        if byte_offset % itemsize or block_stride % itemsize:
            raise ValueError("byte_offset and block_stride must be dtype-aligned")
        typed = raw_tensor.view(dtype)
        cache = torch.as_strided(
            typed,
            size=(num_blocks, block_size, row_width),
            stride=(block_stride // itemsize, row_width, 1),
            storage_offset=typed.storage_offset() + byte_offset // itemsize,
        )
        row_bytes = row_width * itemsize
        if block_stride % (block_size * row_bytes):
            # Blocks whole rows apart: kernels read the strided cache as flat rows.
            if block_stride % row_bytes:
                raise ValueError("block_stride must be a whole number of rows")
            return cls(cache, cache, block_size, block_stride // row_bytes)
        # Bind only the addressed physical span. Unrelated slab tail bytes need
        # not be divisible by a page payload (e.g. an aligned next layer).
        span_rows = (num_blocks - 1) * (block_stride // row_bytes) + block_size if num_blocks else 0
        attention_cache = torch.as_strided(
            typed, (span_rows // block_size, block_size, row_width),
            (block_size * row_width, row_width, 1),
            typed.storage_offset() + byte_offset // itemsize,
        )
        return cls(cache, attention_cache, block_size, block_stride // row_bytes)


# ---------------------------------------------------------------------------
# resolved HiSparse config
# ---------------------------------------------------------------------------
def _hisparse_config(vllm_config: Any) -> Any | None:
    attention_config = getattr(vllm_config, "attention_config", None)
    return getattr(attention_config, "hisparse_config", None)


def _config_field(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


@dataclass(frozen=True, slots=True)
class ResolvedHiSparseConfig:
    top_k: int
    device_buffer_size: int
    # Most host rows one request's decode rows can select in a step: every
    # verification row's top-k.
    max_union_rows: int
    eager_host_mirror: bool = True

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: Any,
        model_top_k: int,
        block_size: int | None = None,
    ) -> "ResolvedHiSparseConfig | None":
        config = _hisparse_config(vllm_config)
        if config is None:
            return None
        max_query_len = compat.max_decode_query_len(
            getattr(vllm_config, "attention_config", None) or vllm_config
        )
        min_device_buffer_size = max_query_len * model_top_k
        configured_size = _config_field(config, "device_buffer_size")
        if configured_size is None:
            device_buffer_size = (max_query_len + 1) * model_top_k
        else:
            device_buffer_size = int(configured_size)
        if device_buffer_size < min_device_buffer_size:
            raise ValueError(
                "HiSparse device_buffer_size must cover every decode query's "
                "index_topk rows. Got "
                f"device_buffer_size={device_buffer_size}, "
                f"max_decode_query_len={max_query_len}, index_topk={model_top_k}; "
                f"expected at least {min_device_buffer_size}."
            )
        max_device_buffer_size = int(torch.iinfo(torch.int16).max) + 1
        if device_buffer_size > max_device_buffer_size:
            raise ValueError(
                "HiSparse device_buffer_size exceeds the int16 slot-index limit: "
                f"got {device_buffer_size}, maximum is {max_device_buffer_size}."
            )
        if configured_size is not None and block_size is not None:
            padding = -device_buffer_size % block_size
            if padding:
                logger.warning(
                    "HiSparse device_buffer_size=%d is not aligned to the %d-token "
                    "kernel block size and allocates %d unused padding rows per hot "
                    "group. Use %d to use all allocated rows.",
                    device_buffer_size, block_size, padding,
                    device_buffer_size + padding,
                )
        return cls(
            top_k=int(model_top_k),
            device_buffer_size=device_buffer_size,
            max_union_rows=min_device_buffer_size,
            eager_host_mirror=bool(_config_field(config, "eager_host_mirror", True)),
        )


# ---------------------------------------------------------------------------
# host pool
# ---------------------------------------------------------------------------
def _device_shared_memory_bytes(device_index: int) -> int:
    """Per-block shared memory the residency resolver may use on this device."""
    try:
        props = torch.cuda.get_device_properties(device_index)
    except Exception:
        return 64 * 1024
    for attr in ("shared_memory_per_block_optin", "shared_memory_per_block", "sharedMemPerBlock"):
        value = getattr(props, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return 64 * 1024


def residency_shared_memory_bytes(config: "ResolvedHiSparseConfig") -> int:
    """Minimum shared memory the residency resolver needs per block.

    Upstream ``_check_residency_shared_memory``: union hash keys/values (plus an
    empty slot), per-chunk offsets, five counters, done bits, and the int16
    compacted LRU.
    """
    hot_size = int(config.device_buffer_size)
    num_chunks = -(-hot_size // 32)
    return 4 * (2 * (config.max_union_rows + 1) + 3 * num_chunks + 7) + 2 * hot_size


def check_residency_shared_memory(device: Any, config: "ResolvedHiSparseConfig") -> None:
    """Reject a config whose residency resolver exceeds per-block shared memory."""
    index = getattr(device, "index", None)
    if index is None:
        try:
            index = torch.cuda.current_device()
        except Exception:
            index = 0
    required = residency_shared_memory_bytes(config)
    available = _device_shared_memory_bytes(int(index))
    if required > available:
        raise ValueError(
            "HiSparse residency resolution needs "
            f"{required} B of shared memory per block for "
            f"device_buffer_size={config.device_buffer_size} and "
            f"{config.max_union_rows} rows per request "
            "(decode query length x index_topk), but the device allows "
            f"{available} B. Lower device_buffer_size or num_speculative_tokens."
        )


def check_hisparse_host_memory(pool_bytes: int) -> None:
    """Reject a host-pool allocation that cannot fit in available RAM."""
    if pool_bytes <= 0:
        raise ValueError("HiSparse host pool size must be positive")
    try:
        import psutil
    except Exception:  # pragma: no cover - psutil is a vLLM dependency
        return
    mem = psutil.virtual_memory()
    if pool_bytes > mem.available * 0.95:
        raise ValueError(
            f"HiSparse pinned host pool needs ~{pool_bytes / 2**30:.0f} GiB but only "
            f"{mem.available / 2**30:.0f} GiB of RAM is available. Lower the "
            "HiSparseConnector host_pool_gib or leave headroom for co-tenants."
        )


def _round_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return -(-value // alignment) * alignment


def allocate_pinned_host_pool(
    size: int, *, pin: bool = True
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Allocate an exact-size, page-aligned host KV region.

    Returns ``(backing[:size], registered_region, pinned)``.  A requested pin
    that this stack cannot honor (no host-registration support) degrades to
    pageable memory and reports ``pinned=False`` instead of failing silently.
    """
    if size <= 0:
        raise ValueError("host pool size must be positive")
    padded_size = _round_up(size, HOST_PAGE_SIZE)
    backing = torch.empty(padded_size + HOST_PAGE_SIZE, dtype=torch.int8, device="cpu")
    aligned_offset = (-backing.data_ptr()) % HOST_PAGE_SIZE
    registered = backing[aligned_offset : aligned_offset + padded_size]
    pinned = False
    if pin:
        try:
            compat.pin_tensor(registered)
            pinned = bool(getattr(registered, "is_pinned", lambda: False)())
        except RuntimeError:
            pinned = False
        if not pinned:
            # HCU has no host-registration ranges, but torch can still allocate
            # page-locked memory through HIP; prefer a genuinely pinned pool so
            # H2D/D2H copies can be asynchronous.
            try:
                pinned_backing = torch.empty(
                    padded_size + HOST_PAGE_SIZE, dtype=torch.int8, pin_memory=True
                )
                aligned = (-pinned_backing.data_ptr()) % HOST_PAGE_SIZE
                pinned_registered = pinned_backing[
                    aligned : aligned + padded_size
                ]
                if pinned_registered.is_pinned():
                    registered = pinned_registered
                    pinned = True
            except Exception:  # pragma: no cover - pin_memory unsupported
                pinned = False
    return registered[:size], registered, pinned


class HiSparseHostPool:
    """Keep the single host backing and its exact registration range."""

    def __init__(self, vllm_config: Any = None, kv_cache_config: Any = None) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.backing: torch.Tensor | None = None
        self.registered: torch.Tensor | None = None
        self.pinned: bool = False

    def allocate(self, size: int, *, pin: bool = True) -> torch.Tensor:
        if self.backing is not None:
            if self.backing.numel() != size:
                raise ValueError("HiSparse host pool size changed between allocations")
            return self.backing
        check_hisparse_host_memory(size)
        backing, registered, pinned = allocate_pinned_host_pool(size, pin=pin)
        self.backing, self.registered, self.pinned = backing, registered, pinned
        return backing

    def release(self) -> None:
        """Unregister (best effort) and drop the backing tensor."""
        if self.registered is not None:
            try:
                compat.unpin_tensor(self.registered)
            except RuntimeError:  # pragma: no cover - teardown best effort
                pass
        self.backing = None
        self.registered = None
        self.pinned = False


_host_pools: dict[str, HiSparseHostPool] = {}


def get_hisparse_host_pool(vllm_config: Any, kv_cache_config: Any) -> HiSparseHostPool:
    """Return the engine's host pool, which outlives the profiling KV cache."""
    instance_id = str(getattr(vllm_config, "instance_id", "default") or "default")
    if instance_id not in _host_pools:
        _host_pools[instance_id] = HiSparseHostPool(vllm_config, kv_cache_config)
    return _host_pools[instance_id]


def drop_hisparse_host_pool(vllm_config: Any) -> None:
    pool = _host_pools.pop(str(getattr(vllm_config, "instance_id", "default")), None)
    if pool is not None:
        pool.release()


# ---------------------------------------------------------------------------
# prefill staging remap
# ---------------------------------------------------------------------------
def hisparse_prefill_staging_remap(
    block_table: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Renumber blocks without a data-dependent device allocation.

    Ported verbatim from upstream: the null block keeps id 0, every distinct id
    gets a compact rank 0..N-1, and rows are re-based into the resident row space
    (``unique * block_size + offset``), or -1 for the padding ids.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    block_ids = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=block_table.device),
            block_table.flatten().clamp(min=0).to(torch.int32),
        )
    )
    sorted_ids, permutation = torch.sort(block_ids)
    is_new = torch.cat(
        (
            torch.ones(1, dtype=torch.bool, device=block_table.device),
            sorted_ids[1:] != sorted_ids[:-1],
        )
    )
    compact_sorted = torch.cumsum(is_new, dim=0, dtype=torch.int32) - 1
    inverse = torch.empty_like(compact_sorted)
    inverse.scatter_(0, permutation, compact_sorted)

    unique_ids = torch.full_like(sorted_ids, -1)
    unique_ids.scatter_(0, compact_sorted, sorted_ids)
    valid = (
        torch.arange(sorted_ids.numel(), device=block_table.device)
        <= compact_sorted[-1]
    )
    unique_ids = torch.where(valid, unique_ids, -1)
    new_bt = inverse[1:].view_as(block_table)
    offsets = torch.arange(block_size, dtype=torch.int32, device=block_table.device)
    row_ids = torch.where(
        valid[:, None],
        unique_ids[:, None] * block_size + offsets,
        -1,
    ).view(1, -1)
    return new_bt, row_ids


def hisparse_staging_block_capacity(seq_lens_cpu: torch.Tensor, block_size: int) -> int:
    """Blocks one staging buffer must hold for the batch's sequence lengths."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return int(((seq_lens_cpu + block_size - 1) // block_size).sum())


@dataclass(slots=True)
class HiSparsePrefillStagingPlan:
    block_table: torch.Tensor
    row_ids: torch.Tensor
    dst_rows: torch.Tensor
    miss_mask: torch.Tensor
    block_size: int
    # Host rows with a GPU-resident copy (adopted shadow pages): the flat
    # resident-cache row to read instead of DMAing from host, -1 for misses.
    gpu_row_ids: torch.Tensor | None = None


def build_hisparse_prefill_staging_plan(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    staging_block_capacity: int,
) -> HiSparsePrefillStagingPlan:
    """Build the layer-independent host-cache staging remap (upstream logic)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if staging_block_capacity < 0:
        raise ValueError("staging_block_capacity must be non-negative")
    device = block_table.device
    used = (seq_lens.to(torch.int64) + block_size - 1) // block_size
    packed_offsets = torch.arange(staging_block_capacity, device=device)
    row_ends = torch.cumsum(used, dim=0)
    rows = torch.searchsorted(row_ends, packed_offsets, right=True)
    valid = rows < block_table.shape[0]
    rows = rows.clamp(max=block_table.shape[0] - 1)
    row_starts = torch.cat((torch.zeros_like(row_ends[:1]), row_ends[:-1]))
    columns = packed_offsets - row_starts[rows]
    valid &= columns < block_table.shape[1]
    flat_positions = rows * block_table.shape[1] + columns.clamp(
        max=block_table.shape[1] - 1
    )
    referenced = torch.where(valid, block_table.flatten()[flat_positions], 0)
    referenced_bt, row_ids = hisparse_prefill_staging_remap(referenced, block_size)
    scratch_index = block_table.numel()
    scatter_positions = torch.where(valid, flat_positions, scratch_index)
    remapped = torch.where(valid, referenced_bt.flatten(), 0)
    new_bt_storage = torch.zeros(scratch_index + 1, dtype=torch.int32, device=device)
    new_bt_storage.scatter_(0, scatter_positions, remapped)
    new_bt = new_bt_storage[:-1].view_as(block_table)
    valid_rows = row_ids >= 0
    dst_rows = torch.arange(row_ids.shape[1], dtype=torch.int32, device=device).view(
        1, -1
    )
    return HiSparsePrefillStagingPlan(
        block_table=new_bt,
        row_ids=row_ids,
        dst_rows=dst_rows,
        miss_mask=valid_rows.to(torch.int32),
        block_size=block_size,
    )


def _unavailable(what: str, phase: str) -> None:
    raise NotImplementedError(
        f"HiSparse {what} needs {phase}; ported after the manager wiring "
        "(see MIGRATION §17)."
    )


class HiSparseRuntime:
    """GPU runtime (P2 remainder)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _unavailable("HiSparseRuntime", "P2 (index group + residency kernels)")


class HiSparseIndexGroup:  # pragma: no cover - construction guard only
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _unavailable("HiSparseIndexGroup", "P2 (MLA index-group port)")


class HiSparseCacheHandle:  # pragma: no cover - construction guard only
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _unavailable("HiSparseCacheHandle", "P2/P3 (worker cache handle)")


__all__ = [
    "MIN_STAGED_PREFILL_KV_ROWS",
    "is_hisparse_decode_batch",
    "is_hisparse_group_prefetch_batch",
    "max_swap_rows",
    "PagedCacheView",
    "ResolvedHiSparseConfig",
    "residency_shared_memory_bytes",
    "check_residency_shared_memory",
    "check_hisparse_host_memory",
    "allocate_pinned_host_pool",
    "HiSparseHostPool",
    "get_hisparse_host_pool",
    "drop_hisparse_host_pool",
    "hisparse_prefill_staging_remap",
    "hisparse_staging_block_capacity",
    "HiSparsePrefillStagingPlan",
    "build_hisparse_prefill_staging_plan",
]
