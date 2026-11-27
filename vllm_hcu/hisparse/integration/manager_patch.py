# SPDX-License-Identifier: Apache-2.0
"""Owned host blocks over the wheel BlockPool API; no wheel manager mutation."""
import logging
from contextlib import contextmanager

import torch

from ..decode_step import residency_enabled
from ..lease import LeaseError
from ..manager_glue import SlotCapacityError
from ..residency import PageState

logger = logging.getLogger(__name__)


class HostBlockPool:
    """Map (request, logical page) to actual allocator blocks, never page IDs.

    The supplied pool implements get_new_blocks / free_blocks /
    get_num_free_blocks with the wheel signatures. An allocation reference is
    retained until free; leases forbid releasing that reference. Free/evict
    discards host ownership, so callers must first finish transfers/publication.
    This is an independent pool binding, not a second coordinator host allocator.
    """

    def __init__(self, block_pool, lease_managers):
        self.pool = block_pool
        self.leases = lease_managers
        self._blocks = {}

    def allocate(self, pages):
        if not residency_enabled():
            return {}
        pages = tuple(pages)
        if len(set(pages)) != len(pages):
            raise ValueError('duplicate logical pages')
        for rid, page in pages:
            if rid not in self.leases or page not in self.leases[rid].tracker.pages:
                raise ValueError('page has no registered lease owner')
        missing = [p for p in pages if p not in self._blocks]
        if len(missing) > self.pool.get_num_free_blocks():
            raise SlotCapacityError('host block pool is full')
        blocks = self.pool.get_new_blocks(len(missing)) if missing else []
        # A source-accurate BlockPool always returns the requested number and
        # unique non-null blocks. Reject broken adapters without adopting them.
        if (len(blocks) != len(missing) or any(b.is_null or b.block_id < 0 for b in blocks)
                or len({b.block_id for b in blocks} | {b.block_id for b in self._blocks.values()})
                != len(blocks) + len(self._blocks)):
            self.pool.free_blocks(blocks)
            raise ValueError('allocator returned invalid or aliased host blocks')
        self._blocks.update(zip(missing, blocks))
        return {p: self._blocks[p].block_id for p in pages}

    def free(self, pages):
        if not residency_enabled():
            return
        pages = tuple(dict.fromkeys(pages))
        owned = [p for p in pages if p in self._blocks]
        if any(self.leases[rid].is_pinned(page) for rid, page in owned):
            raise LeaseError('cannot release leased host blocks')
        self.pool.free_blocks([self._blocks[p] for p in owned])
        for page in owned:
            del self._blocks[page]

    evict = free

    def free_request(self, request_id):
        if residency_enabled():
            self.free(p for p in self._blocks if p[0] == request_id)

    def block_table(self, request_ids, num_pages):
        if not residency_enabled():
            return None
        if not isinstance(num_pages, int) or isinstance(num_pages, bool) or num_pages < 0:
            raise ValueError('invalid page-table width')
        request_ids = tuple(request_ids)
        if len(set(request_ids)) != len(request_ids):
            raise ValueError('duplicate request IDs')
        # -1 is absent: host block zero, unlike resident block zero, is usable.
        table = torch.full((len(request_ids), num_pages), -1, dtype=torch.int64)
        for row, rid in enumerate(request_ids):
            for page in range(num_pages):
                if (rid, page) in self._blocks:
                    table[row, page] = self._blocks[rid, page].block_id
        return table

    @contextmanager
    def lease(self, pages, *, step=0):
        if not residency_enabled():
            yield
            return
        held = []
        try:
            for rid, page in dict.fromkeys(pages):
                if (rid, page) not in self._blocks:
                    raise ValueError('host block is not owned')
                leases = self.leases[rid]
                if leases.tracker.pages[page].state is PageState.RESIDENT:
                    leases.acquire(page, step=step)
                else:
                    leases.acquire_transfer(page, step=step)
                held.append((rid, page))
            yield
        finally:
            for rid, page in reversed(held):
                self.leases[rid].release(page)


def bind_resident_blocks(coordinator, request_id, block_ids):
    """[T] Adopt caller-initialized wheel blocks without inventing physical IDs.

    Only HOST pages or unchanged resident bindings can be adopted. Moving or
    dropping an existing resident page requires the spill/restore protocol.
    Preflight every group before changing any allocation.
    """
    if not residency_enabled():
        return
    import heapq
    from ..residency import PageState
    planner = coordinator.planners[request_id]
    groups = tuple(tuple(g) for g in block_ids)
    count = len(planner.tracker.pages)
    supplied_groups = len(groups)
    expected_groups = coordinator.num_resident_groups
    if supplied_groups > expected_groups:
        raise ValueError('incomplete group block lists')
    missing_groups = expected_groups - supplied_groups
    padded_groups = missing_groups + sum(len(g) < count for g in groups)
    padded_pages = missing_groups * count + sum(max(0, count - len(g)) for g in groups)
    # Zero denotes HOST; omitted groups/pages do not invent resident bindings.
    groups += ((0,) * count,) * missing_groups
    groups = tuple(g + (0,) * max(0, count - len(g)) for g in groups)
    if padded_groups:
        logger.warning(
            'HiSparse padded resident block lists: request_id=%s supplied_groups=%d '
            'expected_groups=%d padded_groups=%d padded_pages=%d',
            request_id, supplied_groups, expected_groups, padded_groups, padded_pages)
    changes = []
    for group, (pool, blocks) in enumerate(zip(coordinator.manager.resident_groups, groups)):
        for page in range(count):
            block = blocks[page]
            if not isinstance(block, int) or isinstance(block, bool) or not 0 <= block <= pool.capacity:
                raise ValueError('resident block out of range')
            key = (request_id, page)
            current = pool.page_to_slot.get(key, 0)
            if block == current:
                continue
            if current or planner.tracker.pages[page].state is not PageState.HOST or planner.leases.is_pinned(page):
                raise LeaseError('resident rebinding requires completed spill/restore')
            if block and block not in pool._free:
                raise SlotCapacityError('wheel resident block is already owned')
            if block:
                changes.append((pool, key, block))
        selected = [b for b in blocks[:count] if b]
        if len(selected) != len(set(selected)):
            raise ValueError('duplicate resident block in request')
    # A logical page moves in all groups atomically, or stays host in all groups.
    if any(len({bool(g[p]) for g in groups}) != 1 for p in range(count)):
        raise ValueError('page residency must agree across groups')
    for pool, key, block in changes:
        pool._free.remove(block); heapq.heapify(pool._free)
        pool.page_to_slot[key] = block
    for page in range(count):
        if groups[0][page]:
            planner.tracker.pages[page].state = PageState.RESIDENT
            planner.tracker.pages[page].dirty = True
            coordinator.request_states[request_id].valid_pages.discard(page)
            coordinator.request_states[request_id].ready_prefix_pages = min(
                coordinator.request_states[request_id].ready_prefix_pages, page)
