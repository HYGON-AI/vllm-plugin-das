# SPDX-License-Identifier: Apache-2.0
"""Service executor factory and stream/event ownership. UNTESTED ON DEVICE.

The official connector transports commands via SchedulerOutput, so this runtime
does not synthesize top-k at schedule time. Layer-local swap_in is the barrier.
"""
from collections import deque

import torch


class StreamEventTransport:
    """Retain transfer endpoints until a real stream completion event fires."""
    def __init__(self, device, *, api=None):
        self.api = torch.cuda if api is None else api
        self.stream = self.api.Stream(device=device)
        self.pending = deque()

    def enqueue(self, token, operation, *, owners=()):
        self.stream.wait_stream(self.api.current_stream())
        with self.api.stream(self.stream):
            try:
                operation()
            finally:
                # A failing operation may already have submitted a partial DMA.
                event = self.api.Event()
                event.record(self.stream)
                self.pending.append((token, event, tuple(owners)))
        return event

    def poll(self):
        completed = []
        while self.pending and self.pending[0][1].query():
            token, _, owners = self.pending.popleft()
            completed.append(token)
        return completed

    def drain(self):
        for _, event, _ in self.pending:
            event.synchronize()
        return self.poll()


class OfficialExecutorRuntime:
    """Use upstream residency publication and allocator reuse notifications."""
    def __init__(self, scheduler, connector):
        from .upstream.single_type_kv_cache_manager import HiSparseResidentManager
        self.scheduler, self.connector = scheduler, connector
        self.coordinator = None
        self.group_indices = tuple(i for i, manager in enumerate(
            scheduler.kv_cache_manager.coordinator.single_type_managers)
            if isinstance(manager, HiSparseResidentManager))

    def install(self):
        from .upstream.coordinator import get_hisparse_coordinator
        state = self.connector.connector_scheduler
        if state.coordinator is None:
            # Connector binding supplies speculative import and re-prefill
            # margins. Do not memoize a coordinator with zero defaults first.
            self.connector.bind_kv_cache_manager(self.scheduler.kv_cache_manager)
        self.coordinator = get_hisparse_coordinator(self.scheduler.kv_cache_manager)
        if state.coordinator is not self.coordinator:
            raise RuntimeError('executor and connector disagree on residency owner')
        return self

    def stats(self):
        c = self.coordinator
        if c is None:
            raise RuntimeError('install the HiSparse executor before reading stats')
        return dict(pending_page_transfers=len(c.pending_spills),
                    gpu_free_blocks=c.gpu_pool.get_num_free_blocks(),
                    host_free_blocks=c.get_host_block_pool().get_num_free_blocks())


def create_reclaim_runtime(scheduler, connector):
    """Factory for kv_connector_extra_config.reclaim_runtime_factory."""
    return OfficialExecutorRuntime(scheduler, connector)
