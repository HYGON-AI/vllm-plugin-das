# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse coordinator state machine, CPU-testable slice (P2).

Provenance: adapted from ``vllm/v1/hisparse/coordinator.py`` at vLLM main
(1154 L, snapshot in ``TASK-001/reference/upstream_hisparse/coordinator.py``:
``_PendingPublication`` 39-47, ``_HiSparseRequestState`` 49-73,
``_PendingSpill`` 75-86, import-reservation methods 649-718, promotion budget
733-750).

Ported here (pure bookkeeping, unit-tested):
  * request residency state / pending publication / pending spill dataclasses
  * the host-import reservation machine: ``size_import`` is consumed by the next
    ``record_pending_host_import`` (a size left by a *rejected* admission is
    discarded, exactly as upstream describes), per-request reservations add up
    to ``reserved_import_pages``, and ``update_import_reservation`` releases the
    pages the admitting allocation already holds
  * ``finish_host_import`` (success -> complete) and the bookkeeping half of
    ``complete_host_import`` (valid/ready prefix pages, copies-recorded bump when
    restoring is skipped)
  * ``promotion_budget`` -- the ``max(spare, 0) // num_managers`` cap on how many
    imported pages get GPU-resident shadows

Anything that needs the wheel BlockPool/KVCacheBlock/manager instances
(``_promote_imported_pages`` allocation, page transfers, publishing) stays in the
P2 remainder with explicit pointers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass(slots=True)
class PendingPublication:
    """Host blocks waiting for their prefix to become durable."""

    request: Any
    num_computed_tokens: int
    num_pages: int
    retention_interval: int | None
    replay_boundaries: Sequence[int] = ()
    detached_blocks: list[Any] | None = None
    num_cached_blocks: int = 0


@dataclass(slots=True)
class HiSparseRequestState:
    """Residency bookkeeping for one request.

    A resident page moves through three states: dirty (only the GPU copy
    exists), clean (``valid_pages``: the host copy is complete) and unpinned
    (``unpinned_pages``: clean and its allocation reference was released so the
    pool may reuse it).  ``pinned_clean`` tracks clean pages still holding their
    reference, which only happens before the request can read from host.
    """

    valid_pages: set[int] = field(default_factory=set)
    ready_prefix_pages: int = 0
    pending_pages: dict[int, int] = field(default_factory=dict)
    publication: PendingPublication | None = None
    copies_recorded_blocks: int = 0
    pinned_clean: set[int] = field(default_factory=set)
    unpinned_pages: set[int] = field(default_factory=set)
    # Prefix pages whose GPU copies are adopted after the admitting allocation.
    pages_to_adopt: int = 0
    # The worker holds this request's residency for every page below
    # synced_pages, except the stale pages changed since it was sent.
    synced_pages: int = 0
    stale_pages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class PendingSpill:
    """One planned page transfer between the host tier and resident pages."""

    transfer_id: int
    page: tuple[str, int]
    request_state: HiSparseRequestState
    host_block: Any
    resident_blocks: tuple[Any, ...]
    restore: bool = False
    expected_worker_completions: int = 0
    worker_completions: int = 0
    enqueue_applied: bool = False


def promotion_budget(
    free_blocks: int, transition_watermark: int, num_resident_managers: int
) -> int:
    """How many imported pages may get GPU-resident shadows this step."""
    if num_resident_managers <= 0:
        raise ValueError("num_resident_managers must be positive")
    spare = int(free_blocks) - int(transition_watermark)
    return max(spare, 0) // num_resident_managers


class ImportReservationTracker:
    """The host-import reservation half of ``HiSparseCoordinator``.

    Mirrors upstream semantics documented in ``size_import``/``record_pending_host_import``:
    the admission gate runs in the same ``allocate_slots`` call as the allocation,
    so the next recorded import belongs to that request; a size left behind by a
    rejected admission is discarded on the next record of another request.
    """

    def __init__(self) -> None:
        self.pending_imports: dict[str, int] = {}
        self.import_pages: dict[str, int] = {}
        self.import_reservations: dict[str, int] = {}
        self.sized_import: tuple[str, int] | None = None
        self.resident_requests: set[str] = set()

    # ---- admission sizing ------------------------------------------------
    def size_import(self, request_id: str, num_pages: int) -> None:
        if num_pages < 0:
            raise ValueError("num_pages must be non-negative")
        self.sized_import = (request_id, int(num_pages))

    def discard_sized_import(self) -> None:
        self.sized_import = None

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        self.resident_requests.discard(request_id)
        self.pending_imports[request_id] = int(num_tokens)
        if self.sized_import is not None and self.sized_import[0] == request_id:
            self.import_pages[request_id] = self.sized_import[1]
        self.sized_import = None

    # ---- reservations ----------------------------------------------------
    @property
    def reserved_import_pages(self) -> int:
        return sum(self.import_reservations.values())

    def update_import_reservation(self, request_id: str, num_held_pages: int) -> None:
        pages = self.import_pages.get(request_id)
        if pages is None:
            return
        self._set_import_reservation(request_id, max(pages - int(num_held_pages), 0))
        if num_held_pages >= pages:
            del self.import_pages[request_id]

    def _set_import_reservation(self, request_id: str, num_pages: int) -> None:
        previous = self.import_reservations.pop(request_id, 0)
        if num_pages > 0:
            self.import_reservations[request_id] = num_pages
        del previous  # kept explicit: the property sums the dict

    # ---- completion ------------------------------------------------------
    def finish_host_import(
        self,
        request_id: str,
        *,
        failed: bool,
        on_complete: Callable[[str, int], None] | None = None,
    ) -> None:
        num_tokens = self.pending_imports.pop(request_id, None)
        if num_tokens is None or failed:
            return
        if on_complete is not None:
            on_complete(request_id, num_tokens)

    def complete_host_import_bookkeeping(
        self,
        request_id: str,
        num_computed_tokens: int,
        *,
        block_size: int,
        has_resident_managers: bool = True,
        restore: bool = True,
        get_state: Callable[[str], HiSparseRequestState] | None = None,
    ) -> HiSparseRequestState | None:
        """Bookkeeping half of ``complete_host_import`` (no transfers/publishing)."""
        if not has_resident_managers:
            return None
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        num_pages = int(num_computed_tokens) // block_size
        state = (
            get_state(request_id)
            if get_state is not None
            else HiSparseRequestState()
        )
        state.valid_pages = set(range(num_pages))
        state.ready_prefix_pages = num_pages
        if not restore:
            # Publish the host prefix after cancellation, but skip these pages when
            # indexing GPU copies: their landing blocks were never filled.
            state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
        self.pending_imports.pop(request_id, None)
        self.import_pages.pop(request_id, None)
        self._set_import_reservation(request_id, 0)
        return state


class HiSparseCoordinator:
    """Legacy wheel-manager shell; plugin CPU coordinator lives in coordinator.py."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "HiSparseCoordinator needs the wheel BlockPool/managers, host pool and "
            "page-transfer planning; only its import-reservation and request-state "
            "machines live here. Use vllm_hcu.hisparse.coordinator.HiSparseCoordinator "
            "for the plugin CPU residency protocol (MIGRATION §35)."
        )


__all__ = [
    "PendingPublication",
    "HiSparseRequestState",
    "PendingSpill",
    "promotion_budget",
    "ImportReservationTracker",
    "HiSparseCoordinator",
]
