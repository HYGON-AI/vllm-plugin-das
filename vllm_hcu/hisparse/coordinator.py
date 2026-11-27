# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Plugin-owned CPU control plane for per-step sparse paging.

This deliberately does not bind the wheel's KV manager or attention tables.
Inputs are explicit request-local top-k indices and initialized host pages.
Transfer completion is supplied by the caller; no device/runtime is queried.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .coordinator_state import HiSparseRequestState, ImportReservationTracker
from .manager_glue import HiSparseManagerGlue, SlotCapacityError
from .residency import PageState
from .residency_planner import ResidencyPlanner
from .types import SparseKVOffloadCommand, SparseKVPageTransfer


@dataclass
class OutstandingTransfer:
    request_id: str
    page: int
    transfer: SparseKVPageTransfer
    expected_workers: int
    completed_workers: int = 0


class HiSparseCoordinator:
    def __init__(
        self, *, block_size: int, resident_capacity: int, host_capacity: int,
        num_workers: int = 1, active_tail_pages: int = 0,
        num_resident_groups: int = 1,
    ) -> None:
        if block_size <= 0 or num_workers <= 0 or active_tail_pages < 0:
            raise ValueError("invalid block size, worker count or active-tail policy")
        if num_resident_groups < 1:
            raise ValueError("num_resident_groups must be positive")
        self.num_resident_groups = num_resident_groups
        self.block_size = block_size
        self.manager = HiSparseManagerGlue(resident_capacity, host_capacity, num_resident_groups)
        self.num_workers = num_workers
        self.active_tail_pages = active_tail_pages
        self.planners: dict[str, ResidencyPlanner] = {}
        self.request_states: dict[str, HiSparseRequestState] = {}
        self.imports = ImportReservationTracker()
        self.outstanding_transfers: dict[int, OutstandingTransfer] = {}
        self.finishing_requests: set[str] = set()
        self.step = 0
        self._step_required_pages: dict[str, tuple[int, ...]] = {}

    @property
    def blocked_pages(self) -> dict[str, tuple[int, ...]]:
        """Current readiness of the last plan, recomputed after acknowledgements."""
        return {
            rid: blocked for rid, pages in self._step_required_pages.items()
            if (blocked := tuple(p for p in pages
                                 if self.planners[rid].tracker.pages[p].state
                                 is not PageState.RESIDENT))
        }

    @property
    def blocked(self) -> bool:
        """Nonblocking state-machine predicate; callers defer rather than wait."""
        return bool(self.blocked_pages)

    def register_request(self, request_id: str, num_pages: int, *, resident_pages=()) -> None:
        """Seed pages: host bytes must exist for every page not seeded resident."""
        if request_id in self.finishing_requests:
            raise RuntimeError("request is awaiting transfer/lease cleanup")
        planner = self.planners.get(request_id)
        if planner is None:
            planner = ResidencyPlanner(
                request_id, block_size=self.block_size, manager=self.manager,
                active_tail_pages=self.active_tail_pages,
            )
        # Allocations preserve other requests' accepted host-import reservations.
        new = num_pages - len(planner.tracker.pages)
        other_reserved = (self.reserved_import_pages
                          - self.imports.import_reservations.get(request_id, 0))
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None:
            other_reserved += reclaimer.other_host_reservations(request_id)
        if new > self.manager.host.free_count - other_reserved:
            raise SlotCapacityError("host slots are reserved for pending imports")
        planner.register_pages(num_pages, resident_pages=resident_pages)
        self.planners[request_id] = planner
        state = self.request_states.setdefault(request_id, HiSparseRequestState())
        state.valid_pages.update(p for p, r in planner.tracker.pages.items()
                                 if r.state is PageState.HOST)
        self._refresh_prefix(state)
        self.imports.update_import_reservation(request_id, len(planner.tracker.pages))

    @staticmethod
    def _refresh_prefix(state: HiSparseRequestState) -> None:
        while state.ready_prefix_pages in state.valid_pages:
            state.ready_prefix_pages += 1

    def _record_transfer(self, planner, transfer) -> None:
        page = planner.pending[transfer.transfer_id][0]
        self.outstanding_transfers[transfer.transfer_id] = OutstandingTransfer(
            planner.request_id, page, transfer, self.num_workers,
        )
        self.request_states[planner.request_id].pending_pages[page] = transfer.transfer_id

    def plan_step(self, step_topk_indices: Mapping[str, object]):
        """Plan global LRU spills and available restores across all requests.

        Validate the complete selected working set before mutating any request.
        Unscheduled requests are eligible victims too. Outstanding spills count
        toward reclamation, avoiding repeated eviction while acknowledgements lag.
        """
        from .connector_meta import HiSparseConnectorMetadata

        selected = {}
        for request_id in sorted(step_topk_indices):
            if request_id in self.finishing_requests:
                raise RuntimeError("cannot schedule a finishing request")
            selected[request_id] = self.planners[request_id].needed_pages(
                step_topk_indices[request_id]
            )
            if request_id in self.imports.pending_imports:
                raise RuntimeError("host import must finish before planning")
        if sum(map(len, selected.values())) > self.manager.resident_capacity:
            raise SlotCapacityError("top-k working set exceeds shared resident capacity")
        self._step_required_pages = {rid: tuple(pages) for rid, pages in selected.items()}
        self.step += 1
        for request_id, pages in selected.items():
            planner = self.planners[request_id]
            for page in pages:
                planner.tracker.touch(page, self.step)
        missing = sum(
            self.planners[rid].tracker.pages[p].state is PageState.HOST
            for rid, pages in selected.items() for p in pages
        )
        spilling = sum(not t.transfer.restore for t in self.outstanding_transfers.values())
        budget = max(missing - self.manager.resident_free_count - spilling, 0)
        candidates = sorted(
            (planner.tracker.pages[p].last_touched_step, rid, p)
            for rid, planner in self.planners.items()
            if rid not in self.finishing_requests
            for p in planner.spill_candidates(selected.get(rid, ()))
        )
        transfers = []
        for _, rid, page in candidates[:budget]:
            planner = self.planners[rid]
            planner.step = self.step
            transfer = planner.start_transfer(page, restore=False)
            self._record_transfer(planner, transfer)
            transfers.append(transfer)
        updates = {}
        blocked = {}
        for rid in selected:
            planner = self.planners[rid]
            result = planner.plan(
                [p * self.block_size for p in selected[rid]], self.manager.host,
                self.manager.resident_capacity, allow_spill=False, step=self.step,
            )
            for transfer in result.transfers:
                self._record_transfer(planner, transfer)
            transfers.extend(result.transfers)
            updates[rid] = result.update
            if result.blocked_pages:
                blocked[rid] = tuple(result.blocked_pages)
        # Include victims so a worker can invalidate their mappings next step.
        for _, rid, _ in candidates[:budget]:
            updates[rid] = self.planners[rid].residency_update()
        all_resident = bool(selected) and all(
            record.state is PageState.RESIDENT
            for rid in selected for record in self.planners[rid].tracker.pages.values()
        )
        return HiSparseConnectorMetadata(
            command=SparseKVOffloadCommand(transfers) if transfers else None,
            host_block_copies=(), source_block_ids=(), row_mirrors={},
            all_context_pages_resident=all_resident,
            residency_updates=updates, blocked_pages=blocked,
        )

    def complete_transfer(self, transfer_id: int, *, failed: bool = False) -> None:
        pending = self.outstanding_transfers.get(transfer_id)
        if pending is None:
            return  # late or duplicate acknowledgement after completion/cancellation
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None:
            reclaimer.before_complete(pending, failed=failed)
        planner = self.planners[pending.request_id]
        planner.complete_transfer(transfer_id, failed=failed)
        del self.outstanding_transfers[transfer_id]
        state = self.request_states[pending.request_id]
        state.pending_pages.pop(pending.page, None)
        state.stale_pages.add(pending.page)
        if not failed and not pending.transfer.restore:
            state.valid_pages.add(pending.page)
            self._refresh_prefix(state)
        self._try_free(pending.request_id)

    def spill_request(self, request_id: str) -> list[SparseKVPageTransfer]:
        """Plan unleased resident pages for preemption, retaining host ownership."""
        planner = self.planners[request_id]
        transfers = []
        # Explicit preemption ignores the active-tail policy after step leases
        # drain, but never bypasses a compute or transfer lease.
        tail = planner.tracker.active_tail_pages
        planner.tracker.active_tail_pages = 0
        try:
            for page in planner.spill_candidates():
                transfer = planner.start_transfer(page, restore=False)
                self._record_transfer(planner, transfer)
                transfers.append(transfer)
        finally:
            planner.tracker.active_tail_pages = tail
        return transfers

    def update_spills(self, enqueued_counts, completed_counts) -> None:
        for counts in (enqueued_counts, completed_counts):
            if any(count < 0 for count in counts.values()):
                raise ValueError("worker counts must be non-negative")
        for tid, count in enqueued_counts.items():
            if tid in self.outstanding_transfers:
                pending = self.outstanding_transfers[tid]
                pending.expected_workers = max(pending.expected_workers, count)
        for tid, count in completed_counts.items():
            if tid in self.outstanding_transfers:
                self.outstanding_transfers[tid].completed_workers += count
        for tid, pending in list(self.outstanding_transfers.items()):
            if pending.completed_workers >= pending.expected_workers:
                from .lease import LeaseError
                try:
                    self.complete_transfer(tid)
                except LeaseError:
                    if getattr(self, 'gpu_block_reclaimer', None) is None:
                        raise

    @property
    def reserved_import_pages(self) -> int:
        return self.imports.reserved_import_pages

    def size_import(self, request_id: str, num_pages: int) -> None:
        self.imports.size_import(request_id, num_pages)

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        planner = self.planners.get(request_id)
        if planner is not None and any(
            r.state is not PageState.HOST for r in planner.tracker.pages.values()
        ):
            # Importing new host bytes cannot silently retain an older resident
            # copy. Adoption/invalidation of existing device pages is milestone 2.
            self.imports.discard_sized_import()
            raise RuntimeError("host import requires host-only request pages")
        sized = self.imports.sized_import
        pages = sized[1] if sized and sized[0] == request_id else 0
        held = len(self.planners[request_id].tracker.pages) if request_id in self.planners else 0
        other_reserved = (self.reserved_import_pages
                          - self.imports.import_reservations.get(request_id, 0))
        if max(pages - held, 0) > self.manager.host.free_count - other_reserved:
            self.imports.discard_sized_import()
            raise SlotCapacityError("insufficient unreserved host slots for import")
        self.imports.record_pending_host_import(request_id, num_tokens)
        self.imports.update_import_reservation(request_id, held)

    def finish_host_import(self, request_id: str, *, failed: bool, restore: bool = True) -> None:
        def complete(rid, tokens):
            self.register_request(rid, (tokens + self.block_size - 1) // self.block_size)
            self.imports.complete_host_import_bookkeeping(
                rid, tokens, block_size=self.block_size, restore=restore,
                get_state=self.request_states.__getitem__,
            )

        # On allocation failure retain the pending import so completion can retry.
        tokens = self.imports.pending_imports.get(request_id)
        try:
            self.imports.finish_host_import(request_id, failed=failed, on_complete=complete)
        except Exception:
            if tokens is not None:
                self.imports.pending_imports[request_id] = tokens
            raise
        if failed:
            self._clear_import(request_id)

    def _clear_import(self, request_id: str) -> None:
        self.imports.pending_imports.pop(request_id, None)
        self.imports.import_pages.pop(request_id, None)
        self.imports.import_reservations.pop(request_id, None)
        self.imports.resident_requests.discard(request_id)
        if self.imports.sized_import and self.imports.sized_import[0] == request_id:
            self.imports.discard_sized_import()

    def free(self, request_id: str) -> None:
        """Defer freeing an in-flight request until its transfers/leases drain."""
        self.finishing_requests.add(request_id)
        self._clear_import(request_id)
        self._try_free(request_id)

    def _try_free(self, request_id: str) -> None:
        if request_id not in self.finishing_requests:
            return
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if reclaimer is not None and not reclaimer.quiescent():
            return
        planner = self.planners.get(request_id)
        if planner is not None:
            if planner.pending or planner.leases.pinned_ids():
                return
            planner.free()
            del self.planners[request_id]
        self.request_states.pop(request_id, None)
        self._step_required_pages.pop(request_id, None)
        self.finishing_requests.discard(request_id)

    def release_lease(self, request_id: str, page: int) -> None:
        self.planners[request_id].leases.release(page)
        self._try_free(request_id)

    def has_pending_work(self) -> bool:
        return bool(self.outstanding_transfers or self.finishing_requests
                    or self.imports.pending_imports)
