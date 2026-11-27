# SPDX-License-Identifier: Apache-2.0
"""Connector-facing CPU residency hooks. No engine/wheel monkeypatches.

CPU cache registration uses flat physical rows and identity host mirrors. Real
engine logical-to-host ownership and asynchronous device completion require
later hardware validation; a source registry is not an engine scheduling gate.
"""
from __future__ import annotations

from dataclasses import replace

import torch

from .decode_step import residency_enabled
from .engine_glue import EngineResidencyGlue, EngineSubmission
from .residency import PageState
from .sparse_gather import HostRowSource, get_row_source, register_row_source


def request_id(request):
    rid = getattr(request, 'request_id', None) or getattr(request, 'req_id', None)
    if rid is None:
        raise ValueError('request has no request_id/req_id')
    return rid


class SchedulerEngineHooks:
    """Translate existing connector callbacks to explicit lifecycle operations."""

    def __init__(self, coordinator, *, lifecycle=None):
        self.coordinator = coordinator
        self.lifecycle = lifecycle if lifecycle is not None else EngineResidencyGlue(coordinator)
        self.blocked_steps = 0
        self.last_result = None

    def admit(self, request, blocks=None, num_external_tokens=0):
        if not residency_enabled():
            return
        rid = request_id(request)
        # Explicit page initialization is part of the CPU binding contract. With
        # ordinary requests register only allocated/computed context, not the
        # entire uncomputed prompt. Caller still owns initialization of KV bytes.
        count = getattr(request, 'hisparse_num_pages', None)
        if count is None:
            tokens = max(int(getattr(request, 'num_computed_tokens', 0)), int(num_external_tokens))
            count = (tokens + self.coordinator.block_size - 1) // self.coordinator.block_size
            if blocks is not None:
                getter = getattr(blocks, 'get_block_ids', None)
                ids = getter() if getter is not None else blocks
                if isinstance(ids, (tuple, list)) and ids and isinstance(ids[0], (tuple, list)):
                    count = max(count, len(ids[0]))
        old = self.coordinator.planners.get(rid)
        if old is not None:
            count = max(count, len(old.tracker.pages))
        resident = getattr(request, 'hisparse_resident_pages', ()) if old is None else ()
        self.coordinator.register_request(rid, count, resident_pages=resident)
        self.lifecycle.statuses[rid] = 'active'

    def prepare(self, scheduler_output):
        """Return an EngineStep with a nonblocking can_schedule decision."""
        if not residency_enabled():
            return self.lifecycle.submit(scheduler_output)
        submission = getattr(scheduler_output, 'hisparse_lifecycle', None)
        if submission is None:
            submission = EngineSubmission(
                topk_indices=getattr(scheduler_output, 'hisparse_step_topk_indices', None) or {},
                written_tail_pages=getattr(scheduler_output, 'hisparse_written_tail_pages', None) or {},
            )
        finished = set(submission.finished_requests) | set(getattr(scheduler_output, 'finished_req_ids', ()) or ())
        preempted = set(submission.preempted_requests) | set(getattr(scheduler_output, 'preempted_req_ids', ()) or ())
        submission = replace(submission, finished_requests=tuple(sorted(finished)),
                             preempted_requests=tuple(sorted(preempted - finished)))
        self.last_result = self.lifecycle.submit(submission)
        self.blocked_steps += int(not self.last_result.can_schedule)
        return self.last_result

    def finish(self, *, failed=False):
        result = self.lifecycle.finish(failed=failed)
        reclaimer = getattr(self.coordinator, 'gpu_block_reclaimer', None)
        if reclaimer is not None:
            reclaimer.drain_completed()
            for rid in tuple(self.coordinator.finishing_requests):
                self.coordinator._try_free(rid)
        return result

    def free(self, rid):
        if not residency_enabled():
            return
        self.lifecycle.submit(EngineSubmission(finished_requests=(rid,)))
        self.lifecycle.finish()

    def release_preempted(self, request_ids):
        if not residency_enabled():
            return None
        result = self.lifecycle.submit(EngineSubmission(preempted_requests=tuple(request_ids)))
        self.blocked_steps += int(not result.can_schedule)
        return result

    def runtime_stats(self):
        if not residency_enabled():
            return {}
        records = [p for planner in self.coordinator.planners.values() for p in planner.tracker.pages.values()]
        return dict(
            requests=len(self.coordinator.planners),
            resident_pages=sum(p.state is PageState.RESIDENT for p in records),
            host_pages=sum(p.state is PageState.HOST for p in records),
            spilling_pages=sum(p.state is PageState.SPILLING for p in records),
            restoring_pages=sum(p.state is PageState.RESTORING for p in records),
            transfers=len(self.coordinator.outstanding_transfers),
            planned_transfers=self.coordinator.manager._next_transfer_id - 1,
            leases_held=sum(sum(p.leases._pins.values()) for p in self.coordinator.planners.values()),
            blocked_steps=self.blocked_steps,
            resident_slots=tuple(len(p.page_to_slot) for p in self.coordinator.manager.resident_groups),
        )


class WorkerEngineHooks:
    """CPU host-slot byte views registered at register_kv_caches.

    Layer order is the cache registration order. A one-group transfer uses the
    same block IDs for every layer; otherwise one layer per transfer group is
    required. This explicit CPU layout must be verified against packed MLA
    views before a later device adapter can enable it on hardware.
    """

    def __init__(self, *, block_size, host_capacity, host_pool=None):
        if block_size <= 0 or host_capacity < 0:
            raise ValueError('invalid worker page geometry')
        self.block_size = block_size
        self.host_capacity = host_capacity
        self.host_pool = host_pool
        self.caches = {}
        self.host_views = {}
        self.sources = {}
        self._previous = {}
        self._row_maps = {}
        self._completed = {}
        self._applied = set()
        self._backing = None
        self.copied_rows = 0

    def register_kv_caches(self, kv_caches):
        if not residency_enabled():
            return
        layout, required = {}, 0
        for name, cache in kv_caches.items():
            if isinstance(cache, torch.Tensor) and cache.device.type == 'cuda':
                from .device_adapter import DeviceTensorPolicy
                DeviceTensorPolicy.require_cpu(cache, name)
            if (not isinstance(cache, torch.Tensor) or cache.device.type not in ('cpu', 'cuda')
                    or cache.ndim < 2 or not cache.is_contiguous() or cache.shape[-1] <= 0):
                raise ValueError('CPU registration requires contiguous [rows, width] cache views')
            itemsize = cache.element_size()
            required = (required + itemsize - 1) // itemsize * itemsize
            size = self.host_capacity * self.block_size * cache.shape[-1] * itemsize
            layout[name] = (required, size)
            required += size
        if len({c.data_ptr() for c in kv_caches.values()}) != len(kv_caches):
            raise ValueError('aliased cache pointers require an explicit layer layout')
        backing = getattr(self.host_pool, 'backing', None)
        if backing is None:
            backing = torch.zeros(required, dtype=torch.uint8)
        if (backing.device.type != 'cpu' or not backing.is_contiguous()
                or backing.numel() * backing.element_size() < required):
            raise ValueError('host pool cannot hold the registered layer byte views')
        raw = backing.view(torch.uint8).flatten()
        # Validate the entire registration before releasing old registry bindings.
        for name, cache in kv_caches.items():
            offset, _ = layout[name]
            if (raw.data_ptr() + offset) % cache.element_size():
                raise ValueError('host view is not dtype aligned')
        self.close()
        self._backing = backing
        self.caches = dict(kv_caches)
        for name, cache in self.caches.items():
            offset, size = layout[name]
            host = raw[offset:offset + size].view(cache.dtype).view(-1, cache.shape[-1])
            host.zero_()
            count = min(host.shape[0], cache.numel() // cache.shape[-1])
            host[:count].copy_(cache.reshape(-1, cache.shape[-1])[:count].to('cpu', non_blocking=False))
            self.host_views[name] = host
            self._row_maps[name] = {r: r for r in range(count)}
            self._previous[name] = get_row_source(cache)
            self._publish(name, identity=True)

    def _publish(self, name, *, identity=False):
        mapping = self._row_maps[name]
        ids = torch.tensor(sorted(mapping), dtype=torch.int64)
        values = (self.host_views[name][:len(mapping)] if identity else
                  self.host_views[name][torch.tensor([mapping[r] for r in ids.tolist()], dtype=torch.int64)])
        source = HostRowSource(ids, values)
        self.sources[name] = source
        register_row_source(self.caches[name], source)

    def start_load_kv(self, metadata):
        if not residency_enabled() or metadata is None or metadata.command is None:
            return
        from .connector_meta import _NoopConnectorWorker

        transfers = metadata.command.page_transfers
        if len({t.transfer_id for t in transfers}) != len(transfers):
            raise ValueError('duplicate transfer IDs in worker batch')
        pending = [t for t in transfers if t.transfer_id not in self._applied]
        # Preflight every layer and transfer before copying any layer.
        for layer, (name, cache) in enumerate(self.caches.items()):
            flat = cache.reshape(-1, cache.shape[-1])
            for t in pending:
                if len(t.resident_block_ids) not in (1, len(self.caches)):
                    raise ValueError('transfer groups do not match registered layers')
                block = t.resident_block_ids[0 if len(t.resident_block_ids) == 1 else layer]
                if (block <= 0 or (block + 1) * self.block_size > flat.shape[0]
                        or not 0 <= t.host_block_id < self.host_capacity):
                    raise ValueError('transfer page is out of registered cache range')
        if pending and not self.caches:
            raise ValueError('register caches before submitting transfers')
        worker = _NoopConnectorWorker()
        for layer, (name, cache) in enumerate(self.caches.items()):
            for transfer in pending:
                group = 0 if len(transfer.resident_block_ids) == 1 else layer
                self.copied_rows += worker.apply_transfers(
                    self.host_views[name], cache.reshape(-1, cache.shape[-1]), [transfer],
                    kernel_block_size=self.block_size, resident_source_index=group,
                )
                new_rows = {transfer.resident_block_ids[group] * self.block_size + offset:
                            transfer.host_block_id * self.block_size + offset
                            for offset in range(self.block_size)}
                # Reused host slots must not retain another physical row alias.
                self._row_maps[name] = {row: host_row for row, host_row in self._row_maps[name].items()
                                       if host_row not in new_rows.values() or row in new_rows}
                for offset in range(self.block_size):
                    self._row_maps[name][transfer.resident_block_ids[group] * self.block_size + offset] = (
                        transfer.host_block_id * self.block_size + offset)
            if pending:
                self._publish(name)
        self._completed.update({t.transfer_id: 1 for t in pending})
        self._applied.update(t.transfer_id for t in pending)

    def save_kv_layer(self, layer_name, kv_layer=None):
        if not residency_enabled() or layer_name not in self.caches:
            return
        cache = self.caches[layer_name] if kv_layer is None else kv_layer
        target = self.caches[layer_name]
        if cache is not target:
            raise ValueError('save must reference its registered cache tensor')
        flat = cache.reshape(-1, cache.shape[-1])
        for row, host_row in self._row_maps[layer_name].items():
            self.host_views[layer_name][host_row].copy_(flat[row])
        self._publish(layer_name)

    def build_connector_worker_meta(self):
        if not residency_enabled() or not self._completed:
            return None
        from .connector_meta import HiSparseConnectorWorkerMetadata

        completed, self._completed = self._completed, {}
        return HiSparseConnectorWorkerMetadata(dict(completed), completed)

    def runtime_stats(self):
        if not residency_enabled():
            return {}
        return dict(registered_layers=len(self.caches), host_rows=sum(v.shape[0] for v in self.host_views.values()),
                    copied_rows=self.copied_rows, completed_transfers=len(self._completed))

    def close(self):
        for name, cache in self.caches.items():
            if get_row_source(cache) is self.sources.get(name):
                register_row_source(cache, self._previous.get(name))
        self.caches.clear()
        self.host_views.clear()
        self.sources.clear()
        self._row_maps.clear()
        self._previous.clear()
        self._completed.clear()
        self._applied.clear()
        self._backing = None
