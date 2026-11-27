# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse worker bookkeeping, CPU-testable slice (P3 start).

Provenance: adapted from
``vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py`` at vLLM main
(999 L, snapshot in ``TASK-001/reference/upstream_hisparse/conn_worker.py``:
``_DMADescriptors`` 51-57, ``_SlotMappingStaging`` 60-67,
``_allocate_dma_descriptors`` 70-79, ``_flatten_row_mirrors`` 94-103,
``_select_written_row_mirrors`` 106-155, transfer/host-copy bookkeeping 967-983).

Ported here (pure CPU/numpy arithmetic, unit-tested):
  * DMA descriptor allocation (host int64 tensors + numpy views)
  * slot-mapping staging container
  * row-mirror flattening (request order preserved)
  * ``select_written_row_mirrors``: select and coalesce the GPU-written rows of
    the scheduler-owned envelope, dropping unmappable slots (upstream comment)
  * ``WorkerTransferTracker``: enqueued transfer ids, completion events polled
    with ``event.query()`` and drained, host-copy destination ids

Deferred to P3 with pointers: ``HiSparseConnectorWorker`` itself (DMA streams,
events, cache handles, ``swap_blocks_batch``), mirror enqueueing and the state
invalidation path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, NamedTuple, Sequence

import numpy as np
import torch

from .types import SparseKVRowMirror


class DMADescriptors(NamedTuple):
    src: torch.Tensor
    dst: torch.Tensor
    sizes: torch.Tensor
    src_np: np.ndarray
    dst_np: np.ndarray
    sizes_np: np.ndarray


def allocate_dma_descriptors(size: int) -> DMADescriptors:
    """Host-side int64 descriptor arrays with numpy views (upstream helper)."""
    if size <= 0:
        raise ValueError("descriptor size must be positive")
    src, dst, sizes = (torch.empty(size, dtype=torch.int64) for _ in range(3))
    return DMADescriptors(src, dst, sizes, src.numpy(), dst.numpy(), sizes.numpy())


@dataclass(slots=True)
class SlotMappingStaging:
    """One step's slot-mapping staging: stream + event + candidate mirrors."""

    stream: Any
    event: Any
    slots: torch.Tensor
    candidates: tuple[SparseKVRowMirror, ...] = ()
    num_tokens: int = 0
    source_index: int = 0


def flatten_row_mirrors(
    row_mirrors: Mapping[str, Sequence[SparseKVRowMirror]],
    request_ids: Sequence[str] | None,
) -> tuple[SparseKVRowMirror, ...]:
    """Flatten per-request mirrors in scheduler-request order."""
    ordered_ids = row_mirrors if request_ids is None else request_ids
    return tuple(
        mirror
        for request_id in ordered_ids
        for mirror in row_mirrors.get(request_id, ())
    )


def select_written_row_mirrors(
    candidates: tuple[SparseKVRowMirror, ...],
    source_slots: np.ndarray,
    source_index: int,
) -> tuple[SparseKVRowMirror, ...]:
    """Select and coalesce GPU-written rows from a scheduler-owned envelope."""
    source_slots = np.asarray(source_slots, dtype=np.int64)
    source_slots = source_slots[source_slots >= 0]
    if source_slots.size == 0 or not candidates:
        return ()
    starts = np.asarray([mirror.source_starts for mirror in candidates], dtype=np.int64)
    counts = np.fromiter((mirror.num_rows for mirror in candidates), dtype=np.int64)
    destinations = np.fromiter(
        [mirror.destination_start for mirror in candidates], dtype=np.int64
    )
    if starts.ndim != 2 or source_index >= starts.shape[1]:
        raise RuntimeError("HiSparse row-mirror source index is out of range.")
    source_starts = starts[:, source_index]
    order = np.argsort(source_starts)
    matches = np.searchsorted(source_starts[order], source_slots, side="right") - 1
    candidate_ids = order[np.maximum(matches, 0)]
    offsets = source_slots - source_starts[candidate_ids]
    valid = (matches >= 0) & (offsets < counts[candidate_ids])
    if not np.all(valid):
        # A page the scheduler could not map has no host destination, so its rows
        # are simply not mirrorable this step.
        source_slots = source_slots[valid]
        candidate_ids = candidate_ids[valid]
        offsets = offsets[valid]
        if source_slots.size == 0:
            return ()
    sources = starts[candidate_ids] + offsets[:, None]
    destinations = np.asarray(destinations)[candidate_ids] + offsets
    boundaries = (
        np.flatnonzero(
            (candidate_ids[1:] != candidate_ids[:-1])
            | (np.diff(destinations) != 1)
            | np.any(np.diff(sources, axis=0) != 1, axis=1)
        )
        + 1
    )
    run_starts = np.concatenate(([0], boundaries)).astype(np.int64)
    run_ends = np.concatenate((boundaries, [destinations.size])).astype(np.int64)
    return tuple(
        SparseKVRowMirror(
            source_starts=tuple(int(value) for value in sources[start]),
            destination_start=int(destinations[start]),
            num_rows=int(end - start),
        )
        for start, end in zip(run_starts, run_ends, strict=True)
    )


class WorkerTransferTracker:
    """Transfer/host-copy bookkeeping the connector worker reports each step."""

    def __init__(self) -> None:
        self._pending_transfer_events: deque[tuple[Any, tuple[int, ...]]] = deque()
        self._enqueued_transfer_ids: list[int] = []
        self._completed_host_copy_dst_ids: list[int] = []

    # ---- recording -------------------------------------------------------
    def record_transfer_completion(
        self, transfer_ids: Sequence[int], event: Any
    ) -> None:
        """Queue a completion event; ids are reported enqueued immediately."""
        transfer_ids = tuple(int(t) for t in transfer_ids)
        if not transfer_ids:
            return
        self._pending_transfer_events.append((event, transfer_ids))
        self._enqueued_transfer_ids.extend(transfer_ids)

    def record_host_copy_dst(self, dst_block_id: int) -> None:
        self._completed_host_copy_dst_ids.append(int(dst_block_id))

    def record_host_copy_dsts(self, dst_block_ids: Sequence[int]) -> None:
        self._completed_host_copy_dst_ids.extend(int(b) for b in dst_block_ids)

    # ---- draining --------------------------------------------------------
    def take_completed_host_copies(self) -> list[int]:
        completed = self._completed_host_copy_dst_ids
        self._completed_host_copy_dst_ids = []
        return completed

    def take_transfer_updates(self) -> tuple[list[int], list[int]]:
        """Return ``(newly enqueued, completed)`` transfer ids for this step."""
        enqueued = self._enqueued_transfer_ids
        self._enqueued_transfer_ids = []
        completed: list[int] = []
        while self._pending_transfer_events:
            event, transfer_ids = self._pending_transfer_events[0]
            query = getattr(event, "query", None)
            if query is None or not query():
                break
            self._pending_transfer_events.popleft()
            completed.extend(transfer_ids)
        return enqueued, completed

    @property
    def pending_events(self) -> int:
        return len(self._pending_transfer_events)


def copy_host_pages_to_resident(
    host_cache: torch.Tensor,
    resident_cache: torch.Tensor,
    transfers: Sequence[Any],
    *,
    kernel_block_size: int,
    resident_source_index: int = 0,
) -> int:
    """torch reference for upstream ``_restore_pages`` (host pages -> resident pages).

    The compiled worker builds DMA descriptors from raw addresses; the HCU port
    cannot (no address-based swap op yet), so the reference path copies whole
    kernel blocks with ``copy_`` on the current stream.  Caches are 2-D
    ``[rows, row_bytes]``.  Returns the number of rows copied.
    """
    if kernel_block_size <= 0:
        raise ValueError("kernel_block_size must be positive")
    if host_cache.ndim != 2 or resident_cache.ndim != 2:
        raise ValueError("caches must be 2-D [rows, row_bytes]")
    if host_cache.shape[1] != resident_cache.shape[1]:
        raise ValueError(
            "host/resident caches must share the row width, got "
            f"{host_cache.shape[1]} vs {resident_cache.shape[1]}"
        )
    copied = 0
    for transfer in transfers:
        host_rows = int(transfer.host_block_id) * kernel_block_size
        source_index = min(resident_source_index, len(transfer.resident_block_ids) - 1)
        dst_block = int(transfer.resident_block_ids[source_index])
        if dst_block < 0:
            raise ValueError("HiSparse restore destination is out of range (null block)")
        dst_rows = dst_block * kernel_block_size
        if host_rows < 0 or host_rows + kernel_block_size > host_cache.shape[0]:
            raise ValueError("HiSparse restore source is out of range")
        if dst_rows + kernel_block_size > resident_cache.shape[0]:
            raise ValueError("HiSparse restore destination is out of range")
        resident_cache[dst_rows : dst_rows + kernel_block_size].copy_(
            host_cache[host_rows : host_rows + kernel_block_size], non_blocking=True
        )
        copied += kernel_block_size
    return copied


class HiSparseConnectorWorker:
    """Worker shell (P3 remainder)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "HiSparseConnectorWorker needs DMA streams/events, cache handles and "
            "backend.swap_blocks_batch; only its pure bookkeeping is ported so far "
            "(DMADescriptors, row-mirror selection, WorkerTransferTracker)."
        )


__all__ = [
    "DMADescriptors",
    "allocate_dma_descriptors",
    "SlotMappingStaging",
    "flatten_row_mirrors",
    "select_written_row_mirrors",
    "WorkerTransferTracker",
    "copy_host_pages_to_resident",
    "HiSparseConnectorWorker",
]


class CPUCompletionEvent:
    """[T] Explicit event fallback for protocol tests; never an IPC/device event."""
    def __init__(self):
        self._ready = False

    def record(self):
        self._ready = True

    def query(self):
        return self._ready


__all__.append("CPUCompletionEvent")
