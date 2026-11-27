# SPDX-License-Identifier: Apache-2.0
"""Completion-gated return of actual wheel blocks, independent of KV copies.

Binding is explicit: a pool alone is insufficient. The scheduler must also
provide authoritative per-group request tables, a quiescence predicate, and a
synchronous worker-table publisher. No runtime/GPU module is imported here.
"""
from dataclasses import dataclass

from ..lease import LeaseError
from ..manager_glue import SlotCapacityError
from ..residency import PageState


class ReclaimCompatibilityError(RuntimeError):
    pass


@dataclass
class ReclaimedPage:
    host_block: int
    gpu_blocks: tuple[int, ...] | None = None
    released: bool = True


class GpuBlockReclaimer:
    def __init__(self, coordinator, gpu_block_pool):
        self.coordinator = coordinator
        self.pool = gpu_block_pool
        self.managers = None
        self.pages = {}
        self.reservations = {}
        self.changed_requests = set()
        self.finishing_requests = set()
        self.free_blocks_count = 0
        self.allocated_blocks_count = 0
        self.restored_blocks_count = 0
        self.host_reservations = {}

    @property
    def bound(self):
        return self.managers is not None

    def bind_manager(self, kv_cache_manager, *, group_indices, publish, quiescent):
        """Bind ONLY exclusive, unhashed sparse-MLA groups at a drained boundary.

        publish(rid, page, ids) must synchronously update ALL worker tables
        (and invalidate physical-row aliases) before returning. It must support
        republishing the previous tuple on rollback. quiescent() certifies no
        scheduler/worker step or allocation can race this transaction.
        """
        if self.bound:
            if (kv_cache_manager is not self.kv_cache_manager
                    or tuple(group_indices) != self.group_indices):
                raise ReclaimCompatibilityError('reclaimer is already bound')
            return
        if kv_cache_manager.block_pool is not self.pool:
            raise ReclaimCompatibilityError('scheduler and connector pools differ')
        if getattr(self.pool, 'enable_caching', True):
            raise ReclaimCompatibilityError('GPU reclaim requires prefix caching disabled')
        if self.pool.null_block.block_id != 0:
            raise ReclaimCompatibilityError('residency ABI requires null block zero')
        groups = tuple(group_indices)
        if (not groups or len(set(groups)) != len(groups)
                or len(groups) != self.coordinator.num_resident_groups
                or any(not isinstance(g, int) or isinstance(g, bool) or g < 0
                       or g >= len(kv_cache_manager.coordinator.single_type_managers) for g in groups)):
            raise ReclaimCompatibilityError('supply every resident group exactly once')
        native = kv_cache_manager.coordinator
        managers = []
        for group in groups:
            cfg = native.kv_cache_config.kv_cache_groups[group]
            spec = cfg.kv_cache_spec
            specs = getattr(spec, 'kv_cache_specs', None)
            selected = [specs[n] for n in cfg.layer_names] if specs is not None else [spec]
            if (getattr(cfg, 'is_eagle_group', False)
                    or any('indexer' in n for n in cfg.layer_names)
                    or any(getattr(s, 'cache_dtype_str', None) != 'fp8_ds_mla'
                           or s.block_size != self.coordinator.block_size for s in selected)):
                raise ReclaimCompatibilityError('group must contain only target sparse MLA pages')
            manager = native.single_type_managers[group]
            if manager.block_pool is not self.pool:
                raise ReclaimCompatibilityError('groups must use the bound GPU pool')
            managers.append(manager)
        if not callable(publish) or not callable(quiescent) or not quiescent():
            raise ReclaimCompatibilityError('binding requires a drained publisher boundary')
        # A late bind must adopt actual engine IDs, never planner-only slots.
        for rid, planner in self.coordinator.planners.items():
            for page, record in planner.tracker.pages.items():
                if record.state not in (PageState.RESIDENT, PageState.HOST):
                    raise ReclaimCompatibilityError('bind before starting page transfers')
                ids = (tuple(p.page_to_slot[rid, page]
                             for p in self.coordinator.manager.resident_groups)
                       if record.state is PageState.RESIDENT else (0,) * len(managers))
                if ids != tuple(m.req_to_blocks[rid][page].block_id for m in managers):
                    raise ReclaimCompatibilityError('planner IDs are not authoritative engine IDs')
        self.kv_cache_manager = kv_cache_manager
        self.group_indices = groups
        self.managers = tuple(managers)
        self.publish = publish
        self.quiescent = quiescent
        self.coordinator.gpu_block_reclaimer = self
        self.coordinator.manager.gpu_block_reclaimer = self

    def _boundary(self):
        if not self.bound or not self.quiescent():
            raise ReclaimCompatibilityError('GPU block reclamation requires a drained step')

    def _tables(self, key):
        rid, page = key
        tables = [m.req_to_blocks.get(rid) for m in self.managers]
        if any(t is None or page >= len(t) for t in tables):
            raise ReclaimCompatibilityError('logical page has no authoritative table entry')
        return tables

    @staticmethod
    def _exclusive(blocks):
        if (len({b.block_id for b in blocks}) != len(blocks)
                or any(b.is_null or b.ref_cnt != 1 or b.block_hash is not None for b in blocks)):
            raise ReclaimCompatibilityError('only exclusive, unhashed GPU blocks can be reclaimed')

    def _replace(self, key, blocks):
        tables = self._tables(key)
        previous = tuple(t[key[1]] for t in tables)
        try:
            for table, block in zip(tables, blocks):
                table[key[1]] = block
            self.publish(key[0], key[1], tuple(b.block_id for b in blocks))
        except Exception:
            for table, block in zip(tables, previous):
                table[key[1]] = block
            self.publish(key[0], key[1], tuple(b.block_id for b in previous))
            raise
        return previous

    def _return_blocks(self, blocks):
        """Undo a callback that failed before OR after its atomic free.

        Wheel free_blocks is non-throwing for validated block lists. A partial
        allocator-internal corruption cannot be repaired generically: touch()
        must succeed or the scheduler is stopped, never allowed to continue.
        """
        try:
            self.pool.free_blocks(blocks)
        except Exception:
            freed = [b for b in blocks if b.ref_cnt == 0]
            if freed:
                self.pool.touch(freed)
            if any(b.ref_cnt != 1 for b in blocks):
                raise ReclaimCompatibilityError('allocator rollback failed; stop the engine')
            raise
        self.free_blocks_count += len(blocks)

    @property
    def free_count(self):
        owned = len(self.coordinator.manager.resident.page_to_slot)
        return max(0, min(self.coordinator.manager.resident_capacity - owned,
                          self.pool.get_num_free_blocks() // len(self.managers)))

    def allocate_resident(self, key):
        """Reserve restore destinations, leaving all kernel tables NULL."""
        self._boundary()
        if key in self.coordinator.manager.resident.page_to_slot and key not in self.reservations:
            return tuple(p.page_to_slot[key] for p in self.coordinator.manager.resident_groups)
        if key in self.reservations:
            return tuple(b.block_id for b in self.reservations[key])
        if not self.free_count:
            raise SlotCapacityError('authoritative GPU block pool is full')
        if any(not t[key[1]].is_null for t in self._tables(key)):
            raise ReclaimCompatibilityError('restore destination must be a null table entry')
        blocks = tuple(self.pool.get_new_blocks(len(self.managers)))
        try:
            if len(blocks) != len(self.managers):
                raise ReclaimCompatibilityError('allocator returned an incomplete group allocation')
            self._exclusive(blocks)
            if any(b.block_id > p.capacity for b, p in
                   zip(blocks, self.coordinator.manager.resident_groups)):
                raise ReclaimCompatibilityError('engine block ID exceeds registered cache geometry')
        except Exception:
            self._return_blocks(blocks)
            raise
        self.reservations[key] = blocks
        self.allocated_blocks_count += len(blocks)
        return tuple(b.block_id for b in blocks)

    def before_complete(self, pending, *, failed=False):
        """Run after verified worker acknowledgements, before planner commit."""
        self._boundary()
        key = pending.request_id, pending.page
        t = pending.transfer
        planner = self.coordinator.planners[key[0]]
        # Exactly one transfer lease is expected. Compute/external leases must
        # drain too; enqueue is NOT completion and never authorizes free.
        if planner.leases.pin_count(key[1]) != 1:
            raise LeaseError('GPU page still has compute/external leases')
        if not failed and pending.completed_workers < pending.expected_workers:
            raise ReclaimCompatibilityError('D2H/H2D completion has not reached every worker')
        if t.restore:
            blocks = self.reservations[key]
            if tuple(b.block_id for b in blocks) != t.resident_block_ids:
                raise ReclaimCompatibilityError('restore reservation changed')
            if failed:
                self._return_blocks(blocks)
            else:
                self._exclusive(blocks)
                self._replace(key, blocks)  # H2D already verified on all workers
                self.restored_blocks_count += len(blocks)
                self.changed_requests.add(key[0])
            del self.reservations[key]
            self.pages[key] = ReclaimedPage(t.host_block_id,
                None if failed else t.resident_block_ids, failed)
        elif not failed:
            blocks = tuple(table[key[1]] for table in self._tables(key))
            if tuple(b.block_id for b in blocks) != t.resident_block_ids:
                raise ReclaimCompatibilityError('spill source table changed')
            self._exclusive(blocks)
            nulls = (self.pool.null_block,) * len(blocks)
            self._replace(key, nulls)  # every worker invalidates before reuse
            try:
                self._return_blocks(blocks)
            except Exception:
                self._replace(key, blocks)
                raise
            self.changed_requests.add(key[0])
            self.pages[key] = ReclaimedPage(t.host_block_id)

    def release_resident(self, key):
        """Planner bookkeeping follows before_complete; avoid a second free.

        Request destruction is distinct from an active spill: no host copy is
        needed, but the same quiescence and exclusive-ownership rules apply.
        """
        if key in self.pages and self.pages[key].released:
            return
        if key[0] not in self.coordinator.finishing_requests:
            raise ReclaimCompatibilityError('cannot release an unverified active GPU page')
        self._boundary()
        blocks = tuple(t[key[1]] for t in self._tables(key))
        self._exclusive(blocks)
        self._replace(key, (self.pool.null_block,) * len(blocks))
        try:
            self._return_blocks(blocks)
        except Exception:
            self._replace(key, blocks)
            raise
        self.pages.pop(key, None)

    def drain_completed(self):
        for tid, pending in list(self.coordinator.outstanding_transfers.items()):
            if pending.completed_workers >= pending.expected_workers:
                try:
                    self.coordinator.complete_transfer(tid)
                except LeaseError:
                    pass  # next finish retries after the compute lease drains

    def has_pending_block_frees(self):
        return self.bound and (bool(self.finishing_requests) or any(
            not p.transfer.restore for p in self.coordinator.outstanding_transfers.values()))

    def require_resident(self, request_id, pages):
        """Mandatory pre-kernel gate; sentinel 0 is NOT a FlashMLA mask."""
        for page in pages:
            if not isinstance(page, int) or isinstance(page, bool) or page < 0:
                raise ReclaimCompatibilityError('selected page must be a non-negative logical index')
            planner = self.coordinator.planners[request_id]
            if (planner.tracker.pages[page].state is not PageState.RESIDENT
                    or tuple(t[page].block_id for t in self._tables((request_id, page)))
                    != tuple(p.page_to_slot.get((request_id, page), 0)
                             for p in self.coordinator.manager.resident_groups)
                    or any(t[page].is_null for t in self._tables((request_id, page)))):
                raise ReclaimCompatibilityError('restore selected pages before kernel execution')

    def stats(self):
        return dict(gpu_blocks_returned=self.free_blocks_count,
                    gpu_blocks_allocated_for_restore=self.allocated_blocks_count,
                    gpu_blocks_restored=self.restored_blocks_count,
                    gpu_free_blocks=self.pool.get_num_free_blocks(),
                    host_only_pages=sum(p.released for p in self.pages.values()))

    def request_pending(self, rid):
        planner = self.coordinator.planners.get(rid)
        return (not self.quiescent()
                or any(p.request_id == rid for p in self.coordinator.outstanding_transfers.values())
                or bool(planner and planner.leases.pinned_ids()))

    def forget_request(self, rid):
        self.pages = {key: value for key, value in self.pages.items() if key[0] != rid}
        self.changed_requests.discard(rid)
        self.host_reservations.pop(rid, None)

    def other_host_reservations(self, rid):
        return sum(max(count - len(self.coordinator.planners[owner].tracker.pages)
                       if owner in self.coordinator.planners else count, 0)
                   for owner, count in self.host_reservations.items() if owner != rid)

    def reserve_capacity(self, rid, num_pages):
        """Reserve host backing before relaxing native full-sequence admission.

        This reserves capacity, never marks uncomputed KV as initialized. Actual
        new tail blocks still pass through the wheel allocator unchanged.
        """
        self._boundary()
        count = max(num_pages, self.host_reservations.get(rid, 0))
        held = len(self.coordinator.planners[rid].tracker.pages) if rid in self.coordinator.planners else 0
        available = (self.coordinator.manager.host.free_count
                     - self.other_host_reservations(rid) - self.coordinator.reserved_import_pages)
        if max(count - held, 0) > available:
            return False
        self.host_reservations[rid] = count
        return True
