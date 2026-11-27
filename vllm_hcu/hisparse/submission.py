# SPDX-License-Identifier: Apache-2.0
"""Explicit CPU top-k submission, running-step deferral and fake completions.

This adapter admits handles, not engine forwards. A real indexer/device caller
must use this boundary and replace the fake completer with actual events.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .decode_step import finish_decode_step, prepare_decode_step, residency_enabled
from .device_adapter import integer_tensor, _positive
from .index_convert import logical_to_global_indices
from .residency import PageState


@dataclass(frozen=True)
class TopKSubmission:
    request_ids: tuple[str, ...]
    logical_topk_positions: torch.Tensor
    req_id_per_token: torch.Tensor
    block_tables: tuple[torch.Tensor, ...]
    block_size: int
    block_stride_rows: tuple[int, ...]
    device_row_ids: tuple[torch.Tensor, ...]
    valid_counts: tuple[torch.Tensor, ...]
    seq_lens: torch.Tensor | None = None

    @classmethod
    def build(cls, request_ids, logical_topk_positions, req_id_per_token, block_tables, *,
              block_size, block_stride_rows=None, seq_lens=None):
        request_ids = tuple(request_ids)
        tables = ((block_tables,) if isinstance(block_tables, torch.Tensor) or hasattr(block_tables, 'device')
                  else tuple(block_tables))
        strides = ((block_size,) * len(tables) if block_stride_rows is None else
                   (block_stride_rows,) * len(tables) if isinstance(block_stride_rows, int)
                   else tuple(block_stride_rows))
        # Validate before cloning so a non-CPU input cannot trigger a device op.
        _validate_inputs(tuple(request_ids), logical_topk_positions, req_id_per_token,
                         tables, block_size, strides, seq_lens)
        indices, reqs = logical_topk_positions.clone(), req_id_per_token.clone()
        tables = tuple(t.clone() for t in tables)
        lengths = None if seq_lens is None else seq_lens.clone()
        results = [logical_to_global_indices(indices, reqs, table, block_size=block_size,
                                             block_stride_rows=stride, seq_lens=lengths)
                   for table, stride in zip(tables, strides)]
        return cls(tuple(request_ids), indices, reqs, tables, block_size, strides,
                   tuple(r[0] for r in results), tuple(r[1] for r in results), lengths)

    def validate(self):
        _validate_inputs(self.request_ids, self.logical_topk_positions, self.req_id_per_token,
                         self.block_tables, self.block_size, self.block_stride_rows, self.seq_lens)
        if len(self.device_row_ids) != len(self.block_tables) or len(self.valid_counts) != len(self.block_tables):
            raise ValueError('one device-row/count tensor is required per group')
        for table, stride, ids, counts in zip(self.block_tables, self.block_stride_rows,
                                              self.device_row_ids, self.valid_counts):
            integer_tensor(ids, 'device row IDs')
            integer_tensor(counts, 'valid counts')
            expected_ids, expected_counts = logical_to_global_indices(
                self.logical_topk_positions, self.req_id_per_token, table,
                block_size=self.block_size, block_stride_rows=stride, seq_lens=self.seq_lens)
            if (ids.dtype != torch.int64 or counts.dtype != torch.int32
                    or not torch.equal(ids, expected_ids) or not torch.equal(counts, expected_counts)):
                raise ValueError('submitted device rows/counts disagree with logical top-k and block tables')


def _validate_inputs(request_ids, indices, reqs, tables, block_size, strides, seq_lens):
    _positive(block_size, 'block_size')
    if (any(not isinstance(r, str) or not r for r in request_ids)
            or len(set(request_ids)) != len(request_ids)):
        raise ValueError('request IDs must be unique nonempty strings')
    integer_tensor(indices, 'logical top-k')
    integer_tensor(reqs, 'request indices')
    if indices.ndim < 2 or reqs.shape != (indices.shape[0],):
        raise ValueError('logical top-k and request-index shapes do not match')
    if bool(((reqs < 0) | (reqs >= len(request_ids))).any()):
        raise ValueError('query row refers to an unknown request')
    if not tables or len(strides) != len(tables):
        raise ValueError('supply block tables and strides for every group')
    for table, stride in zip(tables, strides):
        integer_tensor(table, 'block table')
        _positive(stride, 'block stride')
        if stride < block_size or table.ndim != 2 or table.shape[0] != len(request_ids):
            raise ValueError('block table shape or stride does not match submission')
        if bool((indices >= table.shape[1] * block_size).any()):
            raise ValueError('logical top-k exceeds block-table bounds')
        if bool((table < 0).any()):
            raise ValueError('block tables must use zero for a missing resident page')
    if seq_lens is not None:
        integer_tensor(seq_lens, 'sequence lengths')
        if seq_lens.shape != (len(request_ids),) or bool((seq_lens < 0).any()):
            raise ValueError('invalid sequence lengths')
        if indices.numel():
            limit = seq_lens[reqs.long()].reshape((-1,) + (1,) * (indices.ndim - 1))
            if bool(((indices >= 0) & (indices >= limit)).any()):
                raise ValueError('logical top-k exceeds sequence length')


@dataclass(frozen=True)
class Deferred:
    reason: str
    request_ids: tuple[str, ...] = ()
    metadata: object = None

    @property
    def can_schedule(self):
        return False


@dataclass
class Admitted:
    submission: TopKSubmission
    step: object
    finished: bool = False
    _owner: object = field(default=None, repr=False)

    @property
    def can_schedule(self):
        return not self.finished


class CompletionTopology:
    """Unique (request, group, worker) completions for each logical transfer."""

    def __init__(self, num_resident_groups: int, num_workers: int = 1):
        self.num_resident_groups = _positive(num_resident_groups, 'resident group count')
        self.num_workers = _positive(num_workers, 'worker count')
        self._pending = {}

    def expect(self, transfer_id: int, request_id: str):
        _positive(transfer_id, 'transfer ID')
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('invalid completion request ID')
        if transfer_id in self._pending:
            raise ValueError('transfer is already registered for completion')
        self._pending[transfer_id] = (request_id, set())

    def complete(self, transfer_id: int, request_id: str, group: int, worker: int = 0) -> bool:
        owner, seen = self._pending[transfer_id]
        if (owner != request_id or not isinstance(group, int) or isinstance(group, bool)
                or not 0 <= group < self.num_resident_groups
                or not isinstance(worker, int) or isinstance(worker, bool)
                or not 0 <= worker < self.num_workers):
            raise ValueError('completion request/group/worker does not match its topology')
        event = (group, worker)
        if event in seen:
            return False
        seen.add(event)
        return len(seen) == self.num_resident_groups * self.num_workers

    def pending_for(self, request_id):
        return tuple(tid for tid, (rid, seen) in self._pending.items()
                     if rid == request_id and len(seen) < self.num_resident_groups * self.num_workers)

    def cancel(self, transfer_id):
        """Drop expectations after the coordinator cancels/frees a transfer."""
        self._pending.pop(transfer_id, None)


class CPUFakeCompleter:
    """Bookkeeping acknowledgements only: does not copy bytes or emulate events."""

    def __init__(self, coordinator, topology: CompletionTopology):
        if (topology.num_resident_groups != coordinator.num_resident_groups
                or topology.num_workers != coordinator.num_workers):
            raise ValueError('completion topology must match the coordinator')
        self.coordinator = coordinator
        self.topology = topology

    def complete(self, transfer_id, request_id, group, worker=0):
        ready = self.topology.complete(transfer_id, request_id, group, worker)
        if ready:
            n = self.topology.num_workers
            self.coordinator.update_spills({transfer_id: n}, {transfer_id: n})
        return ready


class TopKSubmitter:
    """Enforce deferral at this boundary, before acquiring a running-step handle."""

    def __init__(self, coordinator):
        self.coordinator = coordinator
        self.topology = CompletionTopology(coordinator.num_resident_groups, coordinator.num_workers)
        self.completer = CPUFakeCompleter(coordinator, self.topology)
        self._blocked = {}
        self._active = {}

    def submit(self, submission: TopKSubmission) -> Admitted | Deferred:
        if not residency_enabled():
            return Deferred('residency_disabled')
        submission.validate()
        c = self.coordinator
        if len(submission.block_tables) != c.num_resident_groups or submission.block_size != c.block_size:
            raise ValueError('submission page/group geometry must match coordinator')
        topk = {rid: submission.logical_topk_positions[submission.req_id_per_token == row]
                for row, rid in enumerate(submission.request_ids)
                if bool((submission.req_id_per_token == row).any())}
        if any(rid not in c.planners for rid in topk):
            raise ValueError('top-k request must be admitted to the coordinator first')
        needed = {rid: c.planners[rid].needed_pages(ids) for rid, ids in topk.items()}
        for rid in topk:
            for tid in self.topology.pending_for(rid):
                if tid not in c.outstanding_transfers:
                    self.topology.cancel(tid)
            if rid in self._active:
                return Deferred('request_running', (rid,))
            if self.topology.pending_for(rid) or c.planners[rid].pending:
                return Deferred('transfers_pending', (rid,))
            owner, pages = self._blocked.get(rid, (None, ()))
            previous = (set(pages) if owner is c.planners[rid] else set()) | set(c.blocked_pages.get(rid, ()))
            previous = {p for p in previous if c.planners[rid].tracker.pages[p].state is not PageState.RESIDENT}
            if previous - set(needed[rid]):
                return Deferred('blocked_pages', (rid,))
        # Refuse a stale physical mapping once the needed pages have arrived.
        for row, rid in enumerate(submission.request_ids):
            for page in needed.get(rid, ()):
                if c.planners[rid].tracker.pages[page].state is PageState.RESIDENT:
                    for group, table in enumerate(submission.block_tables):
                        if int(table[row, page]) != c.manager.resident_groups[group].page_to_slot[rid, page]:
                            return Deferred('stale_block_table', (rid,))
        step = prepare_decode_step(c, topk)
        for transfer in step.transfers:
            self.topology.expect(transfer.transfer_id, c.outstanding_transfers[transfer.transfer_id].request_id)
        if step.blocked:
            self._blocked.update({rid: (c.planners[rid], pages)
                                  for rid, pages in step.metadata.blocked_pages.items()})
            finish_decode_step(step)  # release partial compute leases; transfer pins survive
            return Deferred('blocked_pages', tuple(sorted(step.metadata.blocked_pages)), step.metadata)
        admitted = Admitted(submission, step, _owner=self)
        for rid in topk:
            self._blocked.pop(rid, None)
            self._active[rid] = admitted
        return admitted

    def finish(self, admitted: Admitted):
        if admitted._owner is not self:
            raise ValueError('admitted handle does not belong to this submitter')
        if admitted.finished:
            return dict(admitted.step.stats)
        owners = [rid for rid, handle in self._active.items() if handle is admitted]
        if not owners and admitted.step.pinned_pages:
            raise ValueError('admitted handle does not belong to this submitter')
        stats = finish_decode_step(admitted.step)
        for rid in owners:
            del self._active[rid]
        admitted.finished = True
        return stats
