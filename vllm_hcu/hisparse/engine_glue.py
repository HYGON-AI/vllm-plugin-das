# SPDX-License-Identifier: Apache-2.0
"""CPU scheduler submission lifecycle; TODO: bind real engine callbacks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .decode_step import (apply_cpu_transfers, finish_decode_step, prepare_decode_step,
                          residency_enabled, _validate_pool_caches)
from .prefill_stage import finish_prefill_stage, prepare_prefill_stage
from .residency import PageState
from .types import SparseKVOffloadCommand


@dataclass(frozen=True)
class RequestAdmission:
    num_pages: int
    resident_pages: tuple[int, ...] = ()


@dataclass
class EngineSubmission:
    admissions: dict[str, RequestAdmission] = field(default_factory=dict)
    topk_indices: dict = field(default_factory=dict)
    written_tail_pages: dict = field(default_factory=dict)
    prefill_seq_lens: dict[str, int] | None = None
    finished_requests: tuple[str, ...] = ()
    preempted_requests: tuple[str, ...] = ()
    kv_caches: Any = None
    batch_topk_indices: Any = None
    req_id_per_token: Any = None
    block_table: Any = None
    request_ids: tuple[str, ...] = ()
    block_stride_rows: int | None = None
    seq_lens: Any = None


@dataclass
class EngineStep:
    enabled: bool
    metadata: Any
    submission: Any
    handle: Any = None
    kind: str = 'decode'
    deferred_for_preemption: bool = False
    finished: bool = False
    global_ids: Any = None
    valid_counts: Any = None

    @property
    def can_schedule(self):
        return (not self.finished and not self.deferred_for_preemption
                and self.metadata.can_schedule)


class EngineResidencyGlue:
    """Own step handles and request lifetime, without threads or implicit waits.

    No pool tensors means scheduler-only operation. Bound CPU pools explicitly
    simulate one worker and copy every resident group before acknowledgement.
    Preemption retains initialized host pages for readmission; free releases
    both tiers. New admissions require caller-initialized bytes as in coordinator.
    """

    def __init__(self, coordinator, *, host_cache=None, resident_cache=None):
        self.coordinator = coordinator
        self.host_cache = host_cache
        self.resident_cache = resident_cache
        self.active: EngineStep | None = None
        self.statuses: dict[str, str] = {}
        self.preempting: set[str] = set()
        if residency_enabled():
            _validate_pool_caches(coordinator, host_cache, resident_cache)
            if host_cache is not None and coordinator.num_workers != 1:
                raise ValueError('bound CPU lifecycle simulation requires one worker')

    def _cancel_transfers(self, rid):
        for tid, pending in list(self.coordinator.outstanding_transfers.items()):
            if pending.request_id == rid:
                self.coordinator.complete_transfer(tid, failed=True)

    def _refresh(self):
        for rid in list(self.preempting):
            planner = self.coordinator.planners[rid]
            if (not planner.pending and not planner.leases.pinned_ids()
                    and all(p.state is PageState.HOST for p in planner.tracker.pages.values())):
                self.preempting.remove(rid)
                self.statuses[rid] = 'preempted'
        for rid in list(self.statuses):
            if rid not in self.coordinator.planners:
                self.statuses.pop(rid)

    def submit(self, submission: EngineSubmission) -> EngineStep:
        from .connector_meta import HiSparseConnectorMetadata

        if not residency_enabled():
            return EngineStep(False, HiSparseConnectorMetadata.empty(), submission)
        topk = submission.topk_indices
        global_ids = valid_counts = None
        if submission.batch_topk_indices is not None:
            import torch
            from .index_convert import logical_to_global_indices

            if topk:
                raise ValueError('supply batched or per-request indices, not both')
            if (len(submission.request_ids) != submission.block_table.shape[0]
                    or len(set(submission.request_ids)) != len(submission.request_ids)):
                raise ValueError('request IDs must identify the block-table rows uniquely')
            global_ids, valid_counts = logical_to_global_indices(
                submission.batch_topk_indices, submission.req_id_per_token, submission.block_table,
                block_size=self.coordinator.block_size, block_stride_rows=submission.block_stride_rows,
                seq_lens=submission.seq_lens,
            )
            # A zero resident block means HOST, not an invalid logical token.
            # Preserve those selections for restore planning while leaving the
            # physical result/counts unchanged until the page arrives.
            logical_rows, _ = logical_to_global_indices(
                submission.batch_topk_indices, submission.req_id_per_token, submission.block_table,
                block_size=self.coordinator.block_size, block_stride_rows=submission.block_stride_rows,
                seq_lens=submission.seq_lens, null_block_id=None,
            )
            local = torch.where(logical_rows >= 0, submission.batch_topk_indices, -1)
            topk = {rid: local[submission.req_id_per_token == row]
                    for row, rid in enumerate(submission.request_ids)
                    if bool((submission.req_id_per_token == row).any())}
        stopping = set(submission.finished_requests) | set(submission.preempted_requests)
        scheduled = set(topk) | set(submission.prefill_seq_lens or {})
        if stopping & scheduled or set(submission.finished_requests) & set(submission.preempted_requests):
            raise ValueError('a request cannot execute and stop in the same submission')
        if submission.prefill_seq_lens is not None and topk:
            raise ValueError('submit prefill and decode as separate CPU steps')
        if self.active is not None and not self.active.finished:
            if stopping:
                self.finish(failed=True)
            else:
                raise RuntimeError('finish the active engine step before submitting another')
        for rid in sorted(submission.admissions):
            admission = submission.admissions[rid]
            self.coordinator.register_request(rid, admission.num_pages,
                                               resident_pages=admission.resident_pages)
            self.statuses[rid] = 'active'
        for rid in sorted(set(submission.finished_requests)):
            self._cancel_transfers(rid)
            self.coordinator.free(rid)
            self.preempting.discard(rid)
            self.statuses[rid] = 'finishing'
        transfers = []
        for rid in sorted(set(submission.preempted_requests)):
            if rid not in self.coordinator.planners:
                continue
            self._cancel_transfers(rid)
            self.preempting.add(rid)
            self.statuses[rid] = 'preempting'
        try:
            # Retry any preemption whose external leases have since drained.
            for rid in sorted(self.preempting):
                transfers.extend(self.coordinator.spill_request(rid))
            self._refresh()
            if scheduled & self.preempting:
                raise RuntimeError('request preemption is still pending')
            for rid in scheduled:
                if self.statuses.get(rid) == 'preempted':
                    self.statuses[rid] = 'active'
            if submission.prefill_seq_lens is not None:
                import torch

                rids = tuple(submission.prefill_seq_lens)
                handle = prepare_prefill_stage(
                    self.coordinator, rids,
                    torch.tensor([submission.prefill_seq_lens[r] for r in rids], dtype=torch.int64),
                    host_cache=self.host_cache, resident_cache=self.resident_cache,
                )
                kind = 'prefill'
            else:
                handle = prepare_decode_step(
                    self.coordinator, topk,
                    written_tail_pages=submission.written_tail_pages, kv_caches=submission.kv_caches,
                    host_cache=self.host_cache, resident_cache=self.resident_cache,
                )
                kind = 'decode'
        except Exception:
            # No handle/metadata was returned for these new preemption commands.
            # Roll back only this attempt, preserving older outstanding work.
            for transfer in transfers:
                self.coordinator.complete_transfer(transfer.transfer_id, failed=True)
            raise
        metadata = handle.metadata
        all_transfers = transfers + (metadata.command.page_transfers if metadata.command else [])
        if all_transfers:
            # Separate metadata: the decode handle must retain only its own batch.
            from dataclasses import replace

            metadata = replace(metadata, command=SparseKVOffloadCommand(all_transfers))
        if self.preempting:
            from dataclasses import replace

            blocked = dict(metadata.blocked_pages)
            for rid in sorted(self.preempting):
                planner = self.coordinator.planners[rid]
                blocked[rid] = tuple(p for p, record in planner.tracker.pages.items()
                                     if record.state is not PageState.HOST or planner.leases.is_pinned(p))
            metadata = replace(metadata, blocked_pages=blocked)
        self.active = EngineStep(True, metadata, submission, handle, kind,
                                 deferred_for_preemption=bool(self.preempting),
                                 global_ids=global_ids, valid_counts=valid_counts)
        return self.active

    def finish(self, *, failed=False) -> dict:
        step = self.active
        if step is None or step.finished or not step.enabled:
            return {}
        try:
            if step.kind == 'prefill':
                stats = finish_prefill_stage(step.handle)
            else:
                stats = finish_decode_step(step.handle, host_cache=self.host_cache,
                                           resident_cache=self.resident_cache, failed=failed)
            if failed or self.host_cache is not None:
                transfers = [pending.transfer for pending in self.coordinator.outstanding_transfers.values()
                             if pending.request_id in self.preempting]
                if transfers:
                    try:
                        if failed:
                            for transfer in transfers:
                                self.coordinator.complete_transfer(transfer.transfer_id, failed=True)
                        else:
                            stats['preempt_copied_rows'] = apply_cpu_transfers(
                                self.coordinator, transfers, self.host_cache, self.resident_cache)
                    except Exception:
                        for transfer in transfers:
                            self.coordinator.complete_transfer(transfer.transfer_id, failed=True)
                        raise
            self._refresh()
            return stats
        finally:
            step.finished = True
