# SPDX-License-Identifier: Apache-2.0
"""Opt-in capacity acceptance traces over the live aligned allocator and DMA."""
import functools
import json
import os
from pathlib import Path
import time

import torch


class _Trace:
    def __init__(self, directory, role):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'{role}-{os.getpid()}.jsonl'
        self.last_emit = 0

    def write(self, data, force=False):
        now = time.monotonic()
        if not force and now - self.last_emit < 1:
            return
        self.last_emit = now
        with self.path.open('a') as out:
            out.write(json.dumps(dict(time=time.time(), pid=os.getpid(), **data)) + '\n')


def _after(owner, name, callback):
    original = getattr(owner, name)
    @functools.wraps(original)
    def call(*args, **kwargs):
        result = original(*args, **kwargs)
        callback(result, args, kwargs)
        return result
    setattr(owner, name, call)


class SchedulerAudit:
    def __init__(self, coordinator, directory):
        self.c = coordinator
        self.trace = _Trace(directory, 'scheduler')
        self.returned = self.restored = self.resident_peak = self.pool_peak = 0
        pool = coordinator.gpu_pool
        original = pool.unpin_blocks
        @functools.wraps(original)
        def unpin(*args, **kwargs):
            before = pool.get_num_free_blocks()
            result = original(*args, **kwargs)
            self.returned += pool.get_num_free_blocks() - before
            return result
        pool.unpin_blocks = unpin
        _after(pool, 'get_new_blocks', lambda *args: self.sample())
        for manager in coordinator.resident_managers:
            _after(manager, 'allocate_new_blocks', lambda *args: self.sample())
        original_complete = coordinator._complete_host_writes
        @functools.wraps(original_complete)
        def complete():
            pending = {tid: p for tid, p in coordinator.pending_spills.items() if p.restore}
            result = original_complete()
            # Count distinct physical destinations per completed ACK batch.
            self.restored += len({block.block_id for tid, p in pending.items()
                if tid not in coordinator.pending_spills for block in p.resident_blocks})
            return result
        coordinator._complete_host_writes = complete

    def sample(self, emit=False):
        c = self.c
        pool = c.gpu_pool
        used = pool.num_gpu_blocks - pool.get_num_free_blocks()
        assert 0 <= used <= pool.num_gpu_blocks, 'HiSparse GPU pool exceeded capacity'
        self.pool_peak = max(self.pool_peak, used)
        resident = {block.block_id for manager in c.resident_managers
                    for blocks in manager.req_to_blocks.values()
                    for block in blocks if not block.is_null}
        self.resident_peak = max(self.resident_peak, len(resident))
        host_only = 0
        for rid, state in c.request_states.items():
            rows = [manager.get_residency_row(rid) for manager in c.resident_managers]
            host_only += sum(any(page // c.pages_per_block >= len(row)
                                or row[page // c.pages_per_block].is_null for row in rows)
                             for page in state.valid_pages)
        data = dict(gpu_blocks_returned=self.returned, gpu_blocks_restored=self.restored,
                    gpu_blocks_in_use=used, gpu_blocks_capacity=pool.num_gpu_blocks,
                    gpu_blocks_high_water=self.pool_peak, host_only_pages=host_only,
                    resident_blocks=len(resident), resident_high_water_blocks=self.resident_peak,
                    pending_page_transfers=len(c.pending_spills))
        if emit:
            self.trace.write(data)
        return data


def _gpu_storages(value, storages):
    if isinstance(value, torch.Tensor) and value.device.type == 'cuda':
        storage = value.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    elif isinstance(value, (list, tuple)):
        for child in value:
            _gpu_storages(child, storages)


class WorkerAudit:
    def __init__(self, worker, directory):
        self.worker = worker
        self.trace = _Trace(directory, 'worker')
        self.d2h = self.restore_h2d = self.hot_h2d = 0
        def d2h(result, args, kwargs):
            descriptors = args[0] if args else kwargs['descriptors']
            count = args[1] if len(args) > 1 else kwargs['descriptor_count']
            self.d2h += int(descriptors.sizes_np[:count].sum())
        _after(worker, '_submit_dma_descriptors', d2h)
        def restore(result, args, kwargs):
            transfers = args[0] if args else kwargs['transfers']
            self.restore_h2d += len(transfers) * worker.host_block_size * sum(
                cache.shape[-1] * cache.element_size() for cache in worker.resident_caches)
        _after(worker, '_restore_pages', restore)
        def stats(result, args, kwargs):
            if result is not None:
                self.hot_h2d += sum(result.data.get('host_to_device_bytes', ()))
            self.sample()
        _after(worker, 'get_kv_connector_stats', stats)
        if hasattr(worker, 'shutdown'):
            original_shutdown = worker.shutdown
            @functools.wraps(original_shutdown)
            def shutdown():
                if getattr(worker, '_initialized', False):
                    # Include the pending snapshot and counters accumulated
                    # since the last periodic snapshot before unbinding pools.
                    torch.accelerator.synchronize()
                    for runtime in worker.leader_runtimes:
                        group = runtime.index_group
                        if worker._metrics_pending:
                            self.hot_h2d += int(group.swap_stats_host[1]) * group.stats_row_bytes
                        self.hot_h2d += int(group.swap_stats.cpu()[1]) * group.stats_row_bytes
                    worker._release_completed_dma_descriptors()
                    self.sample(force=True)
                return original_shutdown()
            worker.shutdown = shutdown

    def sample(self, force=False):
        worker = self.worker
        storages = {}
        for cache in getattr(worker, 'cache_handles', ()):
            if cache.view is not None:
                _gpu_storages(cache.view.cache, storages)
            hot = getattr(cache.runtime, 'hot', None)
            if hot is not None:
                _gpu_storages(hot.cache, storages)
        config = worker.vllm_config
        for layer in config.compilation_config.static_forward_context.values():
            _gpu_storages(getattr(layer, 'kv_cache', None), storages)
        allocated = sum(storages.values())
        budget = config.cache_config.kv_cache_memory_bytes
        if budget is not None:
            assert allocated <= budget, 'HiSparse GPU KV backings exceeded the byte budget'
        data = dict(GPU_to_CPU_bytes=self.d2h,
                    CPU_to_GPU_bytes=self.restore_h2d + self.hot_h2d,
                    restore_CPU_to_GPU_bytes=self.restore_h2d,
                    hot_CPU_to_GPU_bytes=self.hot_h2d,
                    gpu_kv_backing_bytes=allocated, gpu_kv_budget_bytes=budget,
                    pending_dma_batches=len(getattr(worker, '_pending_dma_descriptors', ())))
        self.trace.write(data, force=force)
        return data


def install_connector_audit(connector, directory):
    """Observe real events; never change allocation or transfer decisions."""
    if getattr(connector, '_hcu_capacity_audit', False):
        return
    scheduler = connector.connector_scheduler
    if scheduler is not None:
        audit = None
        def bind(result, args, kwargs):
            nonlocal audit
            audit = SchedulerAudit(scheduler.coordinator, directory)
        _after(scheduler, 'bind_coordinator', bind)
        def sample(*args):
            if audit is not None:
                audit.sample(emit=True)
        _after(scheduler, 'get_kv_connector_stats', sample)
    if connector.connector_worker is not None:
        WorkerAudit(connector.connector_worker, directory)
    connector._hcu_capacity_audit = True
