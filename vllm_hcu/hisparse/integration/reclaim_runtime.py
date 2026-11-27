# SPDX-License-Identifier: Apache-2.0
"""Synchronous CPU driver for the scheduler/worker reclaim contract.

A live executor must provide its own factory/transport and publish into actual
InputBatch tables on every rank. These local WorkerIntegration tables exercise
that protocol without creating an executor or touching a device.
"""
from ..connector_meta import HiSparseConnectorMetadata
from ..types import SparseKVOffloadCommand
from .gpu_block_reclaim import ReclaimCompatibilityError


class SynchronousReclaimRuntime:
    def __init__(self, scheduler, connector, *, workers, group_indices):
        self.scheduler = scheduler
        self.connector = connector
        self.coordinator = connector.connector_scheduler.coordinator
        self.workers = tuple(workers)
        self.group_indices = tuple(group_indices)
        self._required = None
        if len(self.workers) != self.coordinator.num_workers or not self.workers:
            raise ReclaimCompatibilityError('runtime requires every worker in this TP replica')
        for worker in self.workers:
            worker.bind_reclaim_tables(scheduler.kv_cache_manager, self.group_indices)

    def publish(self, rid, page, ids):
        host_block = self.coordinator.manager.host.page_to_slot[rid, page]
        for worker in self.workers:
            if rid not in worker.reclaim_block_tables or page >= len(worker.reclaim_block_tables[rid]):
                tables = self.scheduler.kv_cache_manager.get_block_ids(rid)
                worker.reclaim_block_tables[rid] = list(zip(*(tables[g] for g in self.group_indices)))
            worker.publish_reclaim_page(rid, page, ids, host_block)

    def required_pages(self):
        result, self._required = self._required, None
        return result

    def _copy_and_ack(self, transfers):
        command = HiSparseConnectorMetadata.empty()
        command.command = SparseKVOffloadCommand(list(transfers))
        # Retain every worker's ACK until all copies succeed. If a later worker
        # fails, its predecessors keep their reports for an idempotent retry.
        for worker in self.workers:
            worker.start_load_kv(command)
        reports = [report for worker in self.workers
                   if (report := worker.build_connector_worker_meta()) is not None]
        if reports:
            report = reports[0]
            for other in reports[1:]:
                report = report.aggregate(other)
            self.coordinator.update_spills(report.enqueued_transfer_counts, report.completed_transfer_counts)

    def prepare(self, topk, *, written_tail_pages=None):
        """Transfer-only retries; all caller-supplied logical hits stay selected."""
        c = self.coordinator
        reclaimer = self.connector.gpu_block_reclaimer
        reclaimer._boundary()
        required = {rid: set(c.planners[rid].needed_pages(indices)) for rid, indices in topk.items()}
        for rid, pages in (written_tail_pages or {}).items():
            required.setdefault(rid, set()).update(pages)
        self._required = None
        # At most spill, restore, resident. No busy wait if a lease blocks a victim.
        for _ in range(3):
            reclaimer.drain_completed()
            pending = [p.transfer for p in c.outstanding_transfers.values()
                       if p.completed_workers < p.expected_workers]
            if pending:
                self._copy_and_ack(pending)
            metadata = c.plan_step({rid: [p * c.block_size for p in sorted(pages)]
                                   for rid, pages in required.items()})
            if metadata.can_schedule:
                for rid, pages in required.items():
                    reclaimer.require_resident(rid, pages)
                self._required = {rid: tuple(sorted(pages)) for rid, pages in required.items()}
                return True
            transfers = metadata.command.page_transfers if metadata.command else []
            if not transfers:
                return False
            # Keep the existing worker copy/byte-check and completion machinery.
            self._copy_and_ack(transfers)
        return False
