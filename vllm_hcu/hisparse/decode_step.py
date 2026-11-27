# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU decode-step protocol: plan, pin, compact, defer, then explicitly finish.

Indices and optional logical KV views are request-local. Optional host/resident
pool tensors use manager slot IDs, with resident block zero reserved. A logical
view supplies the row address space, not an additional authoritative KV tier.
With pool tensors, selected bytes come from those slots; without them, the
logical view plus its registered HostRowSource supplies the bytes.

Prefill staging lives in prefill_stage.py. TODO: device streams and real engine
step submission. No thread waits or device operations belong to this module.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Mapping

import torch

from . import sparse_gather
from .manager_glue import SlotCapacityError
from .residency import PageState


def residency_enabled() -> bool:
    return os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") == "1"


@dataclass
class DecodeStep:
    enabled: bool
    metadata: Any
    compact_caches: Mapping[str, torch.Tensor]
    remapped_topk_indices: Mapping[str, Any]
    unique_rows: dict[str, torch.Tensor] = field(default_factory=dict)
    pinned_pages: dict[str, tuple[int, ...]] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)
    group_compact_caches: tuple = ()
    finished: bool = False
    _coordinator: Any = field(default=None, repr=False)

    @property
    def blocked(self) -> bool:
        return bool(self.metadata.blocked_pages)

    @property
    def can_schedule(self) -> bool:
        return not self.blocked and not self.finished

    @property
    def transfers(self):
        return self.metadata.command.page_transfers if self.metadata.command else []


def group_caches(value, num_groups: int, name: str) -> tuple:
    """Keep the one-group tensor/dict API; require a sequence for multiple groups."""
    if value is None:
        return (None,) * num_groups
    if num_groups == 1 and not isinstance(value, (list, tuple)):
        return (value,)
    if not isinstance(value, (list, tuple)) or len(value) != num_groups:
        raise ValueError(f"{name} requires one entry per resident group")
    return tuple(value)


def _validate_pool_caches(coordinator, host_cache, resident_cache) -> tuple:
    if (host_cache is None) != (resident_cache is None):
        raise ValueError("host_cache and resident_cache must be supplied together")
    hosts = group_caches(host_cache, coordinator.num_resident_groups, "host_cache")
    residents = group_caches(resident_cache, coordinator.num_resident_groups, "resident_cache")
    if host_cache is not None:
        for host, resident, pool in zip(hosts, residents, coordinator.manager.resident_groups):
            for cache in (host, resident):
                if cache.device.type != "cpu" or cache.ndim != 2:
                    raise ValueError("pool caches must be CPU tensors with shape [rows, width]")
            if host.dtype != resident.dtype or host.shape[1] != resident.shape[1]:
                raise ValueError("pool caches must have equal dtype and row width")
            if (host.shape[0] < coordinator.manager.host.capacity * coordinator.block_size
                    or resident.shape[0] < (pool.capacity + 1) * coordinator.block_size):
                raise ValueError("pool cache does not cover its allocated slots")
    return hosts, residents


def apply_cpu_transfers(coordinator, transfers, host_cache, resident_cache) -> int:
    """Copy all resident groups before emitting one worker acknowledgement."""
    from .connector_meta import _NoopConnectorWorker

    hosts, residents = _validate_pool_caches(coordinator, host_cache, resident_cache)
    if host_cache is None:
        raise ValueError("CPU transfer application requires pool tensors")
    transfers = list(transfers)
    if len({t.transfer_id for t in transfers}) != len(transfers):
        raise ValueError("duplicate transfer IDs")
    # Preflight every group before writing the first group's bytes.
    for t in transfers:
        if len(t.resident_block_ids) != coordinator.num_resident_groups:
            raise ValueError("transfer group count mismatch")
        for block, pool in zip(t.resident_block_ids, coordinator.manager.resident_groups):
            if not 1 <= block <= pool.capacity or not 0 <= t.host_block_id < coordinator.manager.host.capacity:
                raise ValueError("transfer page is out of range")
    worker = _NoopConnectorWorker()
    rows = 0
    for group, (host, resident) in enumerate(zip(hosts, residents)):
        rows += worker.apply_transfers(host, resident, transfers,
                                       kernel_block_size=coordinator.block_size,
                                       resident_source_index=group)
    report = worker.build_connector_worker_meta()
    if report is not None:
        coordinator.update_spills(report.enqueued_transfer_counts, report.completed_transfer_counts)
    return rows


def _compact_request(coordinator, rid, kv, indices, host_cache, resident_cache, group=0):
    """Use the registry for host rows and translate resident slot row addresses."""
    planner = coordinator.planners[rid]
    rows = torch.unique(indices[indices >= 0].to(torch.int64), sorted=True)
    previous = sparse_gather.get_row_source(kv)
    source = previous
    resident_rows = []
    physical_rows = []
    if host_cache is not None:
        host_rows, host_physical = [], []
        for row in rows.tolist():
            page, offset = divmod(row, coordinator.block_size)
            key = planner.key(page)
            if planner.tracker.pages[page].state in (PageState.HOST, PageState.RESTORING):
                host_rows.append(row)
                host_physical.append(coordinator.manager.host.page_to_slot[key]
                                     * coordinator.block_size + offset)
            else:  # RESIDENT or SPILLING: the resident bytes are still authoritative.
                resident_rows.append(row)
                physical_rows.append(coordinator.manager.resident_groups[group].page_to_slot[key]
                                     * coordinator.block_size + offset)
        source = sparse_gather.HostRowSource(
            torch.tensor(host_rows, dtype=torch.int64),
            host_cache[torch.tensor(host_physical, dtype=torch.int64)],
        )
        sparse_gather.register_row_source(kv, source)
    try:
        scratch, remapped, unique = sparse_gather.build_compact_cache(
            kv, indices, sparse_gather.get_row_source(kv),
        )
        if resident_rows:
            positions = torch.searchsorted(unique, torch.tensor(resident_rows, dtype=unique.dtype))
            scratch[positions] = resident_cache[torch.tensor(physical_rows, dtype=torch.int64)]
    finally:
        if host_cache is not None:
            sparse_gather.register_row_source(kv, previous)
    host_count = int(torch.isin(unique, source.row_ids).sum()) if source is not None else 0
    return scratch, remapped, unique, host_count


def prepare_decode_step(
    coordinator, step_topk_indices: Mapping[str, Any], *,
    written_tail_pages: Mapping[str, Any] | None = None,
    kv_caches: Mapping[str, torch.Tensor] | None = None,
    host_cache: torch.Tensor | None = None,
    resident_cache: torch.Tensor | None = None,
    num_resident_groups: int | None = None,
) -> DecodeStep:
    """Return a lease-owning step handle; ``can_schedule=False`` means defer.

    ``written_tail_pages`` contains logical page IDs, including pages outside
    top-k. They count toward capacity and are protected before victim selection.
    All already-resident required pages acquire compute leases; transfer leases
    protect pages not yet restored. Finish *every* enabled handle, even blocked
    handles. Finish applies copies only when explicitly given pool tensors.

    Omitting ``kv_caches`` performs planner-only preparation for the scheduler.
    With the residency flag off, caches and indices pass through by identity.
    """
    from .connector_meta import HiSparseConnectorMetadata

    if not residency_enabled():
        return DecodeStep(False, HiSparseConnectorMetadata.empty(),
                          kv_caches if kv_caches is not None else {}, step_topk_indices)
    if num_resident_groups is not None and num_resident_groups != coordinator.num_resident_groups:
        raise ValueError("resident group count must match the coordinator")
    host_groups, resident_groups = _validate_pool_caches(coordinator, host_cache, resident_cache)
    kv_groups = group_caches(kv_caches, coordinator.num_resident_groups, "kv_caches")
    tails = written_tail_pages or {}
    if set(tails) - set(step_topk_indices):
        raise ValueError("written tails must belong to requests in the decode step")
    if kv_caches is not None and any(set(kvs) != set(step_topk_indices) for kvs in kv_groups):
        raise ValueError("supply a logical KV view for every decode request")
    required, tensors, normalized_tails = {}, {}, {}
    for rid in sorted(step_topk_indices):
        if rid in coordinator.finishing_requests or rid in coordinator.imports.pending_imports:
            raise RuntimeError("cannot prepare a finishing request or pending import")
        planner = coordinator.planners[rid]
        needed = planner.needed_pages(step_topk_indices[rid])
        tail_indices = tails.get(rid, ())
        if isinstance(tail_indices, torch.Tensor):
            if tail_indices.device.type != "cpu" or tail_indices.ndim != 1:
                raise ValueError("written tail page tensors must be 1-D and on CPU")
            tail_indices = tail_indices.tolist()
        tail = sorted(set(tail_indices))
        if any(not isinstance(p, Integral) or isinstance(p, bool)
               or p not in planner.tracker.pages for p in tail):
            raise ValueError("written tail pages must be registered integer page IDs")
        normalized_tails[rid] = tail
        required[rid] = sorted(set(needed) | set(tail))
        if kv_caches is not None:
            for kvs, host in zip(kv_groups, host_groups):
                kv = kvs[rid]
                if kv.device.type != "cpu" or kv.ndim < 2 or kv.shape[-1] <= 0:
                    raise ValueError("logical KV views must be CPU tensors with a row width")
                if kv.numel() // kv.shape[-1] < len(planner.tracker.pages) * coordinator.block_size:
                    raise ValueError("logical KV view must cover the request's page address space")
                indices = torch.as_tensor(step_topk_indices[rid], device="cpu")
                if indices.numel() == 0:
                    indices = indices.to(torch.int64)
                if indices.dtype not in (torch.int32, torch.int64):
                    raise ValueError("decode top-k tensors must have int32 or int64 dtype")
                tensors[rid] = indices
                source = sparse_gather.get_row_source(kv)
                if source is not None:
                    if (source.row_ids.device.type != "cpu" or source.host_rows.device.type != "cpu"
                            or source.host_rows.ndim != 2 or source.host_rows.shape[1] != kv.shape[-1]
                            or source.host_rows.dtype != kv.dtype):
                        raise ValueError("registered row source must match the CPU logical KV view")
                if host is not None and (kv.dtype != host.dtype
                                              or kv.shape[-1] != host.shape[1]):
                    raise ValueError("logical KV and pool cache dtype/width must match")
    if sum(map(len, required.values())) > coordinator.manager.resident_capacity:
        raise SlotCapacityError("top-k plus written tails exceeds resident capacity")

    pinned = {}
    metadata = None
    try:
        # Pin before planning: a written tail outside top-k must never be a victim.
        for rid, pages in required.items():
            planner = coordinator.planners[rid]
            held = []
            pinned[rid] = held
            for page in pages:
                if planner.tracker.pages[page].state is PageState.RESIDENT:
                    planner.leases.acquire(page, step=coordinator.step + 1)
                    held.append(page)
        metadata = coordinator.plan_step({
            rid: [p * coordinator.block_size for p in pages] for rid, pages in required.items()
        })
        compact, remapped, unique = {}, {}, {}
        stats = dict(rows=0, host_rows=0, invalid=0, pinned_pages=sum(map(len, pinned.values())),
                     blocked=int(bool(metadata.blocked_pages)))
        group_compact = []
        for group, (kvs, host, resident) in enumerate(zip(kv_groups, host_groups, resident_groups)):
            group_result = {}
            for rid, indices in tensors.items():
                group_result[rid], remapped[rid], unique[rid], host_count = _compact_request(
                    coordinator, rid, kvs[rid], indices, host, resident, group,
                )
                stats['rows'] += int(unique[rid].numel())
                stats['host_rows'] += host_count
                if group == 0:
                    stats['invalid'] += int((indices < 0).sum())
            group_compact.append(group_result)
        compact = group_compact[0]
        if not metadata.blocked_pages:
            for rid, pages in normalized_tails.items():
                state = coordinator.request_states[rid]
                for page in pages:
                    coordinator.planners[rid].tracker.touch(page, coordinator.step, dirty=True)
                    state.valid_pages.discard(page)
                    state.ready_prefix_pages = min(state.ready_prefix_pages, page)
        metadata.pinned_pages = {rid: tuple(pages) for rid, pages in pinned.items() if pages}
        return DecodeStep(
            True, metadata, compact, remapped if kv_caches is not None else step_topk_indices,
            unique_rows=unique, pinned_pages=metadata.pinned_pages, stats=stats,
            _coordinator=coordinator, group_compact_caches=tuple(group_compact),
        )
    except Exception:
        if metadata is not None and metadata.command is not None:
            for transfer in metadata.command.page_transfers:
                coordinator.complete_transfer(transfer.transfer_id, failed=True)
        for rid, pages in pinned.items():
            for page in pages:
                coordinator.release_lease(rid, page)
        raise


def finish_decode_step(
    step: DecodeStep, *, host_cache: torch.Tensor | None = None,
    resident_cache: torch.Tensor | None = None, failed: bool = False,
) -> dict[str, int]:
    """Release this handle's leases, optionally applying its CPU transfer batch.

    No cache arguments means planner-only finish: transfer pins/commands stay
    outstanding for worker acknowledgement. Supplying both caches applies the
    batch and reports one worker's completion. ``failed`` cancels owned commands.
    Repeated finish is idempotent. Never finishes another handle's transfers.
    """
    if not step.enabled or step.finished:
        return dict(step.stats)
    coordinator = step._coordinator
    stats = dict(step.stats, copied_rows=0, spills=0, restores=0, released_pages=0)
    try:
        _validate_pool_caches(coordinator, host_cache, resident_cache)
        if failed:
            for transfer in step.transfers:
                coordinator.complete_transfer(transfer.transfer_id, failed=True)
        elif host_cache is not None:
            transfers = [t for t in step.transfers if t.transfer_id in coordinator.outstanding_transfers]
            stats['copied_rows'] = apply_cpu_transfers(coordinator, transfers, host_cache, resident_cache)
            stats['restores'] = sum(t.restore for t in transfers)
            stats['spills'] = len(transfers) - stats['restores']
    except Exception:
        for transfer in step.transfers:
            coordinator.complete_transfer(transfer.transfer_id, failed=True)
        raise
    finally:
        for rid, pages in step.pinned_pages.items():
            for page in pages:
                coordinator.release_lease(rid, page)
                stats['released_pages'] += 1
        step.finished = True
        stats['pending_transfers'] = len(coordinator.outstanding_transfers)
        step.stats = stats
    return dict(stats)
