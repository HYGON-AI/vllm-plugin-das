# SPDX-License-Identifier: Apache-2.0
"""CPU prefill source staging. TODO: real engine prefill/attention submission."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .decode_step import _validate_pool_caches, residency_enabled
from .residency import PageState
from .runtime import (HiSparsePrefillStagingPlan, build_hisparse_prefill_staging_plan,
                      hisparse_staging_block_capacity)


@dataclass
class PrefillStage:
    enabled: bool
    metadata: object
    plan: HiSparsePrefillStagingPlan | None = None
    group_caches: tuple = ()
    group_resident_row_ids: tuple = ()
    pinned_pages: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    finished: bool = False
    _coordinator: object = field(default=None, repr=False)

    @property
    def can_schedule(self):
        return self.metadata.can_schedule and not self.finished


def prepare_prefill_stage(coordinator, request_ids, seq_lens, *,
                          host_cache=None, resident_cache=None) -> PrefillStage:
    """Stage registered prefixes, coalescing shared rows/chunks of one request.

    Host slot zero is encoded as block one for the runtime's null-zero plan.
    The same request may appear in multiple prefill chunks. Resident pages are
    read under compute leases; HOST pages hold host-slot and logical leases.
    In-flight pages cause immediate deferral without acquiring source leases.
    """
    from .connector_meta import HiSparseConnectorMetadata

    metadata = HiSparseConnectorMetadata.empty()
    if not residency_enabled():
        return PrefillStage(False, metadata)
    hosts, residents = _validate_pool_caches(coordinator, host_cache, resident_cache)
    if (seq_lens.device.type != 'cpu' or seq_lens.dtype not in (torch.int32, torch.int64)
            or seq_lens.shape != (len(request_ids),) or bool((seq_lens < 0).any())):
        raise ValueError('sequence lengths must be a non-negative CPU integer vector')
    lengths = seq_lens.tolist()
    counts = [(n + coordinator.block_size - 1) // coordinator.block_size for n in lengths]
    required = {}
    for rid, count in zip(request_ids, counts):
        if rid in coordinator.finishing_requests or rid in coordinator.imports.pending_imports:
            raise RuntimeError('prefill request is finishing or awaiting import')
        planner = coordinator.planners[rid]
        if count > len(planner.tracker.pages):
            raise ValueError('prefill sequence exceeds registered pages')
        required.setdefault(rid, set()).update(range(count))
    blocked = {rid: tuple(p for p in sorted(pages) if coordinator.planners[rid].tracker.pages[p].state
                         in (PageState.SPILLING, PageState.RESTORING))
               for rid, pages in required.items()}
    metadata.blocked_pages = {rid: pages for rid, pages in blocked.items() if pages}
    if metadata.blocked_pages:
        return PrefillStage(True, metadata, _coordinator=coordinator)
    width = max(counts, default=0)
    block_table = torch.zeros((len(request_ids), width), dtype=torch.int32)
    for row, (rid, count) in enumerate(zip(request_ids, counts)):
        for page in range(count):
            block_table[row, page] = coordinator.manager.host.page_to_slot[rid, page] + 1
    if width:
        plan = build_hisparse_prefill_staging_plan(
            block_table, seq_lens, coordinator.block_size,
            hisparse_staging_block_capacity(seq_lens, coordinator.block_size),
        )
    else:
        empty = torch.empty((1, 0), dtype=torch.int32)
        plan = HiSparsePrefillStagingPlan(block_table, empty, empty.clone(), empty.clone(),
                                         coordinator.block_size)
    pinned = {}
    try:
        coordinator.step += 1
        for rid, pages in sorted(required.items()):
            planner = coordinator.planners[rid]
            pinned[rid] = []
            for page in sorted(pages):
                if planner.tracker.pages[page].state is PageState.RESIDENT:
                    planner.leases.acquire(page, step=coordinator.step)
                else:
                    planner.leases.acquire_transfer(page, step=coordinator.step)
                coordinator.manager.host.pin((rid, page))
                pinned[rid].append(page)
        encoded = plan.row_ids.flatten().long()
        valid = encoded >= coordinator.block_size  # exclude null block and -1 padding
        host_rows = encoded - coordinator.block_size
        owner = {coordinator.manager.host.page_to_slot[rid, p]: (rid, p)
                 for rid, pages in required.items() for p in pages}
        group_ids = []
        staged = []
        for group, (host, resident) in enumerate(zip(hosts, residents)):
            physical = torch.full_like(encoded, -1)
            for i in valid.nonzero().flatten().tolist():
                slot, offset = divmod(int(host_rows[i]), coordinator.block_size)
                rid, page = owner[slot]
                if coordinator.planners[rid].tracker.pages[page].state is PageState.RESIDENT:
                    physical[i] = (coordinator.manager.resident_groups[group].page_to_slot[rid, page]
                                   * coordinator.block_size + offset)
            group_ids.append(physical.view_as(plan.row_ids))
            if host is not None:
                cache = torch.zeros((encoded.numel(), host.shape[1]), dtype=host.dtype)
                misses = valid & (physical < 0)
                cache[misses] = host[host_rows[misses]]
                hits = physical >= 0
                cache[hits] = resident[physical[hits]]
                staged.append(cache)
        plan.gpu_row_ids = group_ids[0]
        plan.miss_mask = (valid & (group_ids[0].flatten() < 0)).to(torch.int32).view_as(plan.row_ids)
        metadata.pinned_pages = {rid: tuple(pages) for rid, pages in pinned.items() if pages}
        return PrefillStage(True, metadata, plan, tuple(staged), tuple(group_ids),
                            metadata.pinned_pages,
                            dict(rows=int(valid.sum()), host_rows=int(plan.miss_mask.sum())),
                            _coordinator=coordinator)
    except Exception:
        for rid, pages in pinned.items():
            for page in pages:
                coordinator.manager.host.unpin((rid, page))
                coordinator.release_lease(rid, page)
        raise


def finish_prefill_stage(stage: PrefillStage) -> dict:
    if not stage.enabled or stage.finished:
        return dict(stage.stats)
    count = 0
    for rid, pages in stage.pinned_pages.items():
        for page in pages:
            stage._coordinator.manager.host.unpin((rid, page))
            stage._coordinator.release_lease(rid, page)
            count += 1
    stage.finished = True
    stage.stats['released_pages'] = count
    return dict(stage.stats)
