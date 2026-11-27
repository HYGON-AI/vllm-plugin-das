# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse connector metadata and opt-in plugin residency control plane.

Provenance: adapted from
``vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py`` at vLLM
main (423 L, snapshot in ``TASK-001/reference/upstream_hisparse/conn_connector.py``:
metadata 56-92, scheduler shell 95-125).

Ported here (pure data + bookkeeping, unit-tested):
  * ``HiSparseConnectorMetadata`` (command / host block copies / source block ids /
    row mirrors / all-context-resident flag / residency updates)
  * ``HiSparseConnectorWorkerMetadata`` with the upstream ``aggregate`` semantics:
    per-transfer counts add, completed host-copy dst ids union across workers
  * ``HiSparseConnectorScheduler`` shell: async-speculative / draft-lookahead /
    import-step fields, single coordinator binding, request registry

``VLLM_HCU_HISPARSE_RESIDENCY=1`` enables CPU-tested planner metadata from an
explicit top-k input. Synthetic decode metadata also carries written tails and
owns leases until ``finish_decode_step``. The sparse-MLA gather wrapper uses the
same opt-in flag. The worker's synchronous CPU ``apply_transfers`` API is
explicit, while automatic load/save retains its existing no-op behavior.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


def _residency_enabled() -> bool:
    return os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") == "1"


try:  # wheel provides these; local CPU runs fall back to stand-ins
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # type: ignore
        KVConnectorMetadata,
        KVConnectorWorkerMetadata,
    )
except Exception:  # pragma: no cover - exercised outside the wheel

    class KVConnectorMetadata:  # type: ignore[no-redef]
        """Stand-in base for local CPU tests."""

    class KVConnectorWorkerMetadata:  # type: ignore[no-redef]
        """Stand-in base for local CPU tests."""

        def aggregate(self, other: "KVConnectorWorkerMetadata"):  # noqa: D401
            return self


@dataclass
class HiSparseConnectorMetadata(KVConnectorMetadata):  # type: ignore[misc]
    """One step's scheduler-to-worker HiSparse directives."""

    command: Any | None
    host_block_copies: tuple[Any, ...]
    source_block_ids: tuple[int, ...]
    row_mirrors: dict[str, tuple[Any, ...]]
    all_context_pages_resident: bool
    residency_updates: dict[str, Any]
    # CPU milestone protocol: selected pages still awaiting transfer completion.
    # Callers must defer execution until this is empty.
    blocked_pages: dict[str, tuple[int, ...]] = field(default_factory=dict)
    pinned_pages: dict[str, tuple[int, ...]] = field(default_factory=dict)
    runtime_state: Any = None

    @property
    def can_schedule(self) -> bool:
        """A planner decision, never a thread wait or an implicit worker copy."""
        return not self.blocked_pages

    @classmethod
    def empty(cls) -> "HiSparseConnectorMetadata":
        """A no-work step (used before the coordinator has anything to send)."""
        return cls(
            command=None,
            host_block_copies=(),
            source_block_ids=(),
            row_mirrors={},
            all_context_pages_resident=False,
            residency_updates={},
        )

    def has_work(self) -> bool:
        return bool(
            self.command is not None
            or self.host_block_copies
            or self.source_block_ids
            or self.row_mirrors
            or self.residency_updates
            or self.blocked_pages
        )


def _add_counts(first: dict[int, int], second: dict[int, int]) -> dict[int, int]:
    combined = dict(first)
    for transfer_id, count in second.items():
        combined[transfer_id] = combined.get(transfer_id, 0) + int(count)
    return combined


@dataclass
class HiSparseConnectorWorkerMetadata(KVConnectorWorkerMetadata):  # type: ignore[misc]
    """Worker-reported transfer completion, merged across workers."""

    enqueued_transfer_counts: dict[int, int] = field(default_factory=dict)
    completed_transfer_counts: dict[int, int] = field(default_factory=dict)
    completed_host_copy_dst_ids: tuple[int, ...] = ()

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        if not isinstance(other, HiSparseConnectorWorkerMetadata):
            raise TypeError(
                f"cannot aggregate {type(other).__name__} into "
                "HiSparseConnectorWorkerMetadata"
            )
        return HiSparseConnectorWorkerMetadata(
            enqueued_transfer_counts=_add_counts(
                self.enqueued_transfer_counts, other.enqueued_transfer_counts
            ),
            completed_transfer_counts=_add_counts(
                self.completed_transfer_counts, other.completed_transfer_counts
            ),
            # Every worker runs the same copies, so a union is the ack.
            completed_host_copy_dst_ids=tuple(
                {*self.completed_host_copy_dst_ids, *other.completed_host_copy_dst_ids}
            ),
        )


class HiSparseConnectorScheduler:
    """Scheduler-side connector state (shell; planner needs a live coordinator)."""

    def __init__(
        self,
        *,
        async_speculative: bool,
        draft_kv_lookahead: int = 0,
        import_step_tokens: int = 0,
    ) -> None:
        if draft_kv_lookahead < 0:
            raise ValueError("draft_kv_lookahead must be non-negative")
        if import_step_tokens < 0:
            raise ValueError("import_step_tokens must be non-negative")
        self.coordinator: Any | None = None
        self.async_speculative = bool(async_speculative)
        self.draft_kv_lookahead = int(draft_kv_lookahead)
        self.import_step_tokens = int(import_step_tokens)
        self.requests: dict[str, Any] = {}
        self.decode_step = None
        self.engine_glue = None
        self.engine_hooks = None
        self.engine_group_indices = None

    def bind_coordinator(self, coordinator: Any) -> None:
        if self.coordinator is not None:
            raise RuntimeError("HiSparse connector coordinator is already bound")
        self.coordinator = coordinator

    def register_request(self, request: Any) -> None:
        from .engine_hooks import request_id

        req_id = request_id(request)
        self.requests[req_id] = request

    def _hooks(self):
        if self.engine_hooks is None:
            from .integration.engine_patch import EngineIntegration as SchedulerEngineHooks

            self.engine_hooks = SchedulerEngineHooks(self.coordinator, lifecycle=self.engine_glue)
            self.engine_hooks.engine_group_indices = self.engine_group_indices
            self.engine_glue = self.engine_hooks.lifecycle
        return self.engine_hooks

    def admit(self, request, blocks=None, num_external_tokens=0):
        self.register_request(request)
        if _residency_enabled():
            self._hooks().admit(request, blocks, num_external_tokens)

    def finish_request(self, req_id: str) -> None:
        self.requests.pop(req_id, None)
        if _residency_enabled() and self.coordinator is not None:
            self._hooks().free(req_id)

    def release_preempted(self, request_ids):
        return self._hooks().release_preempted(request_ids) if _residency_enabled() else None

    def runtime_stats(self):
        return self._hooks().runtime_stats() if _residency_enabled() else {}

    def get_connector_stats(self) -> Any | None:
        """Upstream stats snapshot; needs the host block pool (P3)."""
        if self.coordinator is None:
            return None
        raise NotImplementedError(
            "HiSparse connector stats need the host BlockPool from the live "
            "coordinator; ported with the P3 worker/coordinator wiring."
        )

    def build_connector_meta(self, scheduler_output: Any) -> HiSparseConnectorMetadata:
        if _residency_enabled():
            if self.coordinator is None:
                raise RuntimeError("residency requires a bound plugin coordinator")
            indices = getattr(scheduler_output, "hisparse_step_topk_indices", None)
            structured = (hasattr(scheduler_output, "scheduled_new_reqs")
                          or getattr(scheduler_output, "hisparse_lifecycle", None) is not None
                          or getattr(scheduler_output, "hisparse_written_tail_pages", None) is not None
                          or bool(getattr(scheduler_output, "finished_req_ids", None))
                          or bool(getattr(scheduler_output, "preempted_req_ids", None)))
            if structured:
                result = self._hooks().prepare(scheduler_output)
                self.decode_step = (result.handle if getattr(result, 'kind', None) == 'decode' else None)
                return self._hooks().publish_runtime(result.metadata)
            if indices is None:
                return HiSparseConnectorMetadata.empty()
            metadata = self.coordinator.plan_step(indices)
            self._hooks().blocked_steps += int(not metadata.can_schedule)
            return self._hooks().publish_runtime(metadata)
        raise NotImplementedError(
            "build_connector_meta needs HiSparseCoordinator.advance_scheduled and "
            "the page-transfer planner (P3); metadata dataclasses and the shell are "
            "ported, the planner is not."
        )

    def finish_decode_step(self, *, failed: bool = False):
        """Finish synthetic scheduler preparation; worker copies remain explicit."""
        if self.engine_glue is not None and self.engine_glue.active is not None:
            return self.engine_glue.finish(failed=failed)
        if self.decode_step is None:
            return {}
        from .decode_step import finish_decode_step

        return finish_decode_step(self.decode_step, failed=failed)

    def update_connector_output(self, connector_output: Any) -> None:
        if not _residency_enabled() or self.coordinator is None:
            return
        for rid in getattr(connector_output, "finished_recving", None) or ():
            self.coordinator.finish_host_import(
                rid, failed=rid in (getattr(connector_output, "failed_recving", None) or ()),
            )
        metadata = getattr(connector_output, "kv_connector_worker_meta", None)
        if metadata is not None:
            if not isinstance(metadata, HiSparseConnectorWorkerMetadata):
                raise TypeError("expected HiSparseConnectorWorkerMetadata")
            self.coordinator.update_spills(
                metadata.enqueued_transfer_counts, metadata.completed_transfer_counts,
            )
        if self.engine_hooks is not None:
            self.engine_hooks.finish()


def _connector_bases() -> tuple[type, ...]:
    """Wheel connector bases when available (local CPU runs keep a plain class)."""
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # type: ignore
            KVConnectorBase_V1,
            SupportsHMA,
        )

        return (KVConnectorBase_V1, SupportsHMA)
    except Exception:  # pragma: no cover - outside the wheel
        return ()


def _stub(name: str):
    def _not_ported(self, *args, **kwargs):
        raise NotImplementedError(
            f"HiSparseConnector.{name} needs the coordinator/worker data path; "
            "ported in P3 (see MIGRATION §22/§23)."
        )

    _not_ported.__name__ = name
    return _not_ported


class _NoopConnectorWorker:
    """Minimal worker-side connector shell for control-plane E2E runs."""

    def __init__(self) -> None:
        self.registered_caches: dict[str, object] = {}
        self._completed_transfers: dict[int, int] = {}

    def apply_transfers(
        self, host_cache, resident_cache, transfers, *, kernel_block_size: int,
        resident_source_index: int = 0,
    ) -> int:
        """Synchronously apply CPU page copies and retain acknowledgements.

        Explicit reference API only; start_load_kv remains a no-op. Slot zero
        is reserved on the resident tier. The caller must acknowledge the
        resulting worker metadata to advance scheduler-side residency.
        """
        from .types import SparseKVPageTransfer
        from .worker_state import copy_host_pages_to_resident

        if host_cache.device.type != "cpu" or resident_cache.device.type != "cpu":
            raise ValueError("milestone 1 apply_transfers requires CPU caches")
        if (kernel_block_size <= 0 or host_cache.ndim != 2 or resident_cache.ndim != 2
                or host_cache.shape[1] != resident_cache.shape[1]
                or host_cache.dtype != resident_cache.dtype):
            raise ValueError("invalid cache shape, dtype or kernel block size")
        transfers = list(transfers)
        ids = [t.transfer_id for t in transfers]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate transfer ids in one batch")
        # Validate the full batch before any bytes change.
        for transfer in transfers:
            if not 0 <= resident_source_index < len(transfer.resident_block_ids):
                raise ValueError("invalid resident source index")
            block = transfer.resident_block_ids[resident_source_index]
            if (block <= 0 or (block + 1) * kernel_block_size > resident_cache.shape[0]
                    or transfer.host_block_id < 0
                    or (transfer.host_block_id + 1) * kernel_block_size > host_cache.shape[0]):
                raise ValueError("transfer page is out of range")
        rows = 0
        for transfer in transfers:
            if transfer.restore:
                rows += copy_host_pages_to_resident(
                    host_cache, resident_cache, [transfer],
                    kernel_block_size=kernel_block_size,
                    resident_source_index=resident_source_index,
                )
            else:
                reverse = SparseKVPageTransfer(
                    transfer.transfer_id,
                    transfer.resident_block_ids[resident_source_index],
                    (transfer.host_block_id,), restore=True,
                )
                rows += copy_host_pages_to_resident(
                    resident_cache, host_cache, [reverse],
                    kernel_block_size=kernel_block_size,
                )
            self._completed_transfers[transfer.transfer_id] = 1
        return rows

    def register_kv_caches(self, kv_caches) -> None:
        self.registered_caches = dict(kv_caches)

    def start_load_kv(self, *args, **kwargs) -> None:
        return None

    def wait_for_layer_load(self, layer_name) -> None:
        return None

    def save_kv_layer(self, *args, **kwargs) -> None:
        return None

    def wait_for_save(self) -> None:
        return None

    def finish_forward(self) -> None:
        return None

    def reset_capture_state(self) -> None:
        return None

    def build_connector_worker_meta(self):
        if self._completed_transfers:
            completed, self._completed_transfers = self._completed_transfers, {}
            return HiSparseConnectorWorkerMetadata(
                enqueued_transfer_counts=dict(completed),
                completed_transfer_counts=completed,
            )
        return None

    def take_completed_host_copies(self):
        return []

    def take_transfer_updates(self):
        return [], []


def _make_connector_class() -> type:
    bases = _connector_bases()

    def __init__(self, vllm_config, role, kv_cache_config) -> None:
        if not bases:  # pragma: no cover - outside the wheel
            raise RuntimeError("HiSparseConnector needs the vLLM wheel connector base")
        bases[0].__init__(self, vllm_config, role, kv_cache_config)
        host_blocks = getattr(kv_cache_config, "hisparse_host_num_blocks", None)
        if host_blocks is None:
            # The 0.28.1 wheel has no hisparse planner: infer the host pool from
            # the connector's own config so the control plane can boot; the real
            # host-tier allocation is P3 (see MIGRATION 23/24).
            extra = {}
            kvcfg = getattr(vllm_config, "kv_transfer_config", None)
            for attr in ("kv_connector_extra_config", "kv_connector_module_path"):
                value = getattr(kvcfg, attr, None)
                if isinstance(value, dict):
                    extra.update(value)
            host_pool_gib = float(extra.get("host_pool_gib", 2.0))
            block_size = int(getattr(getattr(vllm_config, "cache_config", None), "block_size", 64) or 64)
            page_bytes = max(4096, block_size * 4096)
            self.hisparse_host_block_stride = int(extra.get("host_block_stride", page_bytes))
            self.hisparse_host_num_blocks = int(
                (host_pool_gib * 2**30) // max(self.hisparse_host_block_stride, 1)
            )
            logger.warning(
                "HiSparseConnector: wheel KVCacheConfig has no host-pool fields; "
                "inferred plugin-side host pool %d blocks x %d B (%.1f GiB, P3 data plane)",
                self.hisparse_host_num_blocks,
                self.hisparse_host_block_stride,
                self.hisparse_host_num_blocks * self.hisparse_host_block_stride / 2**30,
            )
        else:
            self.hisparse_host_block_stride = int(
                getattr(kv_cache_config, "hisparse_host_block_stride", 0) or 0
            )
            self.hisparse_host_num_blocks = int(host_blocks)
        self._kv_cache_config = kv_cache_config
        from .capacity import reclaim_options
        reclaim = reclaim_options(vllm_config)
        if reclaim is not None:
            # One host slot holds the packed page of *all* participating
            # layers. The legacy 256-KiB inference undercounts multi-layer KV.
            stride = 0
            for group in kv_cache_config.kv_cache_groups:
                spec = group.kv_cache_spec
                per_layer = getattr(spec, 'kv_cache_specs', None)
                if per_layer is not None:
                    stride += sum(per_layer[n].page_size_bytes for n in group.layer_names)
                else:
                    stride += spec.page_size_bytes * len(group.layer_names)
            if stride <= 0:
                raise ValueError('reclaim requires exact packed host page geometry')
            self.hisparse_host_block_stride = stride
            self.hisparse_host_num_blocks = int(float(reclaim['host_pool_gib']) * 2**30) // stride
        self.connector_scheduler = None
        self.connector_worker = None
        role_name = getattr(role, "name", str(role))
        if "SCHEDULER" in role_name.upper():
            speculative = getattr(vllm_config, "speculative_config", None)
            hisparse_config = getattr(
                getattr(vllm_config, "attention_config", None), "hisparse_config", None
            )
            self.connector_scheduler = HiSparseConnectorScheduler(
                async_speculative=speculative is not None,
                draft_kv_lookahead=int(
                    getattr(hisparse_config, "draft_kv_lookahead", 0) or 0
                ),
                import_step_tokens=int(
                    getattr(hisparse_config, "import_step_tokens", 0) or 0
                ),
            )
            if _residency_enabled():
                from .coordinator import HiSparseCoordinator

                capacity = getattr(kv_cache_config, "hisparse_resident_capacity", None)
                if capacity is None:
                    capacity = max(int(getattr(kv_cache_config, "num_blocks", 0)) - 1, 0)
                from .integration.engine_patch import resident_group_binding
                native_binding=resident_group_binding(kv_cache_config)
                if native_binding is not None:
                    self.connector_scheduler.engine_group_indices=native_binding[0]
                    logger.warning('HiSparse native MLA groups=%s layers=%s',native_binding[0],tuple(native_binding[1]))
                self.connector_scheduler.bind_coordinator(HiSparseCoordinator(
                    block_size=native_binding[2] if native_binding else int(getattr(getattr(vllm_config, "cache_config", None),
                                           "block_size", 64) or 64),
                    resident_capacity=capacity,
                    host_capacity=self.hisparse_host_num_blocks,
                    num_workers=int(getattr(getattr(vllm_config, "parallel_config", None),
                                            "tensor_parallel_size", 1)),
                    num_resident_groups=len(native_binding[0]) if native_binding else int(getattr(kv_cache_config,
                                                   "hisparse_num_resident_groups", 1)),
                ))
        else:
            # Control-plane no-op worker: the cache is registered and forwards run
            # against the GPU cache only.  Host-tier page movement is the P3/P4
            # data plane (worker_state.copy_host_pages_to_resident is the
            # reference implementation being validated separately).
            self.connector_worker = _NoopConnectorWorker()
            # First real data-plane step: allocate the host tier instead of only
            # logging its size.  Pinning may degrade to pageable memory on HCU
            # (no host registration); the pool keeps the backing tensor alive.
            try:
                from . import runtime as _runtime

                pool = _runtime.get_hisparse_host_pool(vllm_config, kv_cache_config)
                nbytes = self.hisparse_host_num_blocks * self.hisparse_host_block_stride
                if pool.backing is None:
                    pool.allocate(nbytes)
                self.host_pool = pool
                self.connector_worker.host_pool = pool
                import torch as _torch

                rss = 0
                try:
                    with open("/proc/self/statm") as fh:
                        rss = int(fh.read().split()[1]) * 4096
                except Exception:
                    pass
                logger.warning(
                    "HiSparseConnector worker: host pool allocated %.2f GiB "
                    "(pinned=%s, process RSS %.2f GiB)",
                    nbytes / 2**30,
                    pool.pinned,
                    rss / 2**30,
                )
                del _torch
            except Exception as exc:  # pragma: no cover - allocation failure path
                if reclaim is not None:
                    raise RuntimeError('HiSparse reclaim requires allocated host backing') from exc
                logger.warning("HiSparseConnector worker: host pool allocation failed: %s", exc)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if _residency_enabled() and self.connector_scheduler is not None:
            from .engine_hooks import request_id

            coordinator = self.connector_scheduler.coordinator
            if coordinator is not None and request_id(request) in coordinator.blocked_pages:
                # Existing connector admission API: None means retry later.
                return None, False
        return 0, None

    def on_new_request(self, request) -> None:
        if _residency_enabled() and self.connector_scheduler is not None:
            self.connector_scheduler.register_request(request)

    def update_state_after_alloc(self, request=None, blocks=None, num_external_tokens=0) -> None:
        if _residency_enabled() and self.connector_scheduler is not None:
            self.connector_scheduler.admit(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        if _residency_enabled() and self.connector_scheduler is not None:
            return self.connector_scheduler.build_connector_meta(scheduler_output)
        return HiSparseConnectorMetadata.empty()

    def submit_topk(self, submission):
        """Explicit plugin indexer seam; the wheel does not synthesize top-k."""
        if _residency_enabled() and self.connector_scheduler is not None:
            self.connector_scheduler._hooks().set_step_input(submission)

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        if _residency_enabled() and reclaimer is not None and reclaimer.bound:
            from .engine_hooks import request_id
            rid = request_id(request)
            reclaimer.finishing_requests.add(rid)
            self.connector_scheduler.requests.pop(rid, None)
            # Native request destruction must drain real worker copies. The
            # standalone lifecycle's cancel helper is only for CPU fake work.
            reclaimer.coordinator.free(rid)
            if rid in reclaimer.coordinator.planners:
                return True, None
            reclaimer.finishing_requests.discard(rid)
            reclaimer.forget_request(rid)
            return False, None
        if _residency_enabled() and self.connector_scheduler is not None:
            from .engine_hooks import request_id

            self.connector_scheduler.finish_request(request_id(request))
        return False, None

    def bind_gpu_block_pool(self, block_pool) -> None:
        previous = getattr(self, 'gpu_block_pool', None)
        if previous is not None and previous is not block_pool:
            raise RuntimeError('cannot replace the HiSparse GPU block pool')
        self.gpu_block_pool = block_pool
        scheduler = getattr(self, 'connector_scheduler', None)
        if (_residency_enabled() and scheduler is not None
                and scheduler.coordinator is not None
                and getattr(self, 'gpu_block_reclaimer', None) is None):
            from .integration.gpu_block_reclaim import GpuBlockReclaimer
            self.gpu_block_reclaimer = GpuBlockReclaimer(scheduler.coordinator, block_pool)

    def bind_gpu_block_manager(self, manager, **kwargs):
        if not _residency_enabled():
            raise RuntimeError('GPU reclaim requires HiSparse residency enabled')
        self.bind_gpu_block_pool(manager.block_pool)
        self.gpu_block_reclaimer.bind_manager(manager, **kwargs)

    def update_connector_output(self, connector_output) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.update_connector_output(connector_output)
            reclaimer = getattr(self, 'gpu_block_reclaimer', None)
            if reclaimer is not None and reclaimer.bound:
                reclaimer.drain_completed()
                for rid in tuple(reclaimer.finishing_requests):
                    reclaimer.coordinator._try_free(rid)
                    if rid not in reclaimer.coordinator.planners:
                        finished = set(getattr(connector_output, 'finished_sending', None) or ())
                        finished.add(rid)
                        connector_output.finished_sending = finished
                        reclaimer.finishing_requests.discard(rid)
                        reclaimer.forget_request(rid)
            if _residency_enabled():
                logger.debug("HiSparse scheduler runtime_stats=%s", self.runtime_stats())
        return None

    def get_kv_connector_stats(self):
        return None

    def runtime_stats(self):
        if not _residency_enabled():
            return {}
        if self.connector_scheduler is not None:
            stats = self.connector_scheduler.runtime_stats()
            reclaimer = getattr(self, 'gpu_block_reclaimer', None)
            if reclaimer is not None and reclaimer.bound:
                stats.update(reclaimer.stats())
            return stats
        hooks = getattr(self, "worker_engine_hooks", None)
        return hooks.runtime_stats() if hooks is not None else {}

    def shutdown(self) -> None:
        hooks = getattr(self, "worker_engine_hooks", None)
        if hooks is not None:
            hooks.close()

    def has_pending_push_work(self) -> bool:
        if _residency_enabled() and self.connector_scheduler is not None:
            return self.connector_scheduler.coordinator.has_pending_work()
        return False

    def has_pending_block_frees(self) -> bool:
        reclaimer = getattr(self, 'gpu_block_reclaimer', None)
        return bool(reclaimer is not None and reclaimer.has_pending_block_frees())

    def start_load_kv(self, *args, **kwargs) -> None:
        hooks = getattr(self, "worker_engine_hooks", None)
        if _residency_enabled() and hooks is not None:
            hooks.start_load_kv(getattr(self, "_connector_metadata", None))

    def handle_preemptions(self, kv_connector_metadata) -> None:
        hooks = getattr(self, "worker_engine_hooks", None)
        if _residency_enabled() and hooks is not None:
            hooks.start_load_kv(kv_connector_metadata)

    def wait_for_layer_load(self, layer_name) -> None:
        return None

    def save_kv_layer(self, layer_name=None, kv_layer=None, attn_metadata=None, **kwargs) -> None:
        hooks = getattr(self, "worker_engine_hooks", None)
        if _residency_enabled() and hooks is not None:
            hooks.save_kv_layer(layer_name, kv_layer)

    def wait_for_save(self) -> None:
        return None

    def register_kv_caches(self, kv_caches) -> None:
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.register_kv_caches(kv_caches)
        if _residency_enabled() and worker is not None:
            from .integration.worker_patch import WorkerIntegration as WorkerEngineHooks

            hooks = getattr(self, "worker_engine_hooks", None)
            if hooks is None:
                hooks = WorkerEngineHooks(
                    block_size=int(getattr(getattr(self._vllm_config, "cache_config", None),
                                           "block_size", 64) or 64),
                    host_capacity=self.hisparse_host_num_blocks,
                    host_pool=getattr(self, "host_pool", None),
                )
                self.worker_engine_hooks = hooks
            hooks.register_kv_caches(kv_caches)
            from .integration.engine_patch import resident_group_binding
            native_binding=resident_group_binding(self._kv_cache_config)
            if native_binding is not None: hooks.residency_layers=native_binding[1]
            logger.debug("HiSparse worker runtime_stats=%s", hooks.runtime_stats())
        else:
            self._run_host_tier_selftest(kv_caches)

    def _run_host_tier_selftest(self, kv_caches) -> None:
        """Move real KV bytes GPU<->host once and verify them (data-plane probe)."""
        import time

        import torch

        pool = getattr(self, "host_pool", None)
        if pool is None or pool.backing is None or not kv_caches:
            return
        try:
            name, cache = next(
                (n, c) for n, c in kv_caches.items()
                if torch.is_tensor(c) and c.numel() > 0 and c.is_cuda
            )
            nbytes = min(1 << 30, pool.backing.numel() // 4, cache.numel())
            if nbytes <= 0:
                return
            host = pool.backing[:nbytes]
            flat = cache.view(torch.uint8).flatten()[:nbytes]
            t0 = time.perf_counter()
            host.copy_(flat, non_blocking=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            scratch = torch.empty_like(flat)
            scratch.copy_(host, non_blocking=False)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            ok = bool(torch.equal(scratch, flat))
            d2h = nbytes / (t1 - t0) / 2**30
            h2d = nbytes / (t2 - t1) / 2**30
            logger.warning(
                "HiSparse data-plane selftest: %s %.1f MiB D2H %.2f GiB/s, "
                "H2D %.2f GiB/s, byte-equal=%s (pinned=%s)",
                name, nbytes / 2**20, d2h, h2d, ok, pool.pinned,
            )
        except Exception as exc:  # pragma: no cover - diagnostics only
            logger.warning("HiSparse data-plane selftest failed: %s", exc)

    def reset_capture_state(self) -> None:
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.reset_capture_state()

    def build_connector_worker_meta(self):
        if _residency_enabled() and self.connector_worker is not None:
            hooks = getattr(self, "worker_engine_hooks", None)
            report = hooks.build_connector_worker_meta() if hooks is not None else None
            direct = self.connector_worker.build_connector_worker_meta()
            return report.aggregate(direct) if report is not None and direct is not None else report or direct
        return None

    def apply_transfers(self, *args, **kwargs):
        if self.connector_worker is None:
            raise RuntimeError("apply_transfers requires the worker role")
        return self.connector_worker.apply_transfers(*args, **kwargs)

    def take_completed_host_copies(self):
        return []

    def take_transfer_updates(self):
        return [], []

    def finish_forward(self) -> None:
        worker = getattr(self, "connector_worker", None)
        if worker is not None:
            worker.finish_forward()

    namespace: dict[str, object] = {
        "__init__": __init__,
        "start_load_kv": start_load_kv,
        "wait_for_layer_load": wait_for_layer_load,
        "save_kv_layer": save_kv_layer,
        "wait_for_save": wait_for_save,
        "register_kv_caches": register_kv_caches,
        "_run_host_tier_selftest": _run_host_tier_selftest,
        "reset_capture_state": reset_capture_state,
        "build_connector_worker_meta": build_connector_worker_meta,
        "apply_transfers": apply_transfers,
        "take_completed_host_copies": take_completed_host_copies,
        "take_transfer_updates": take_transfer_updates,
        "finish_forward": finish_forward,
        "get_num_new_matched_tokens": get_num_new_matched_tokens,
        "update_state_after_alloc": update_state_after_alloc,
        "on_new_request": on_new_request,
        "request_finished": request_finished,
        "submit_topk": submit_topk,
        "handle_preemptions": handle_preemptions,
        "runtime_stats": runtime_stats,
        "build_connector_meta": build_connector_meta,
        "request_finished_all_groups": request_finished_all_groups,
        "bind_gpu_block_pool": bind_gpu_block_pool,
        "bind_gpu_block_manager": bind_gpu_block_manager,
        "update_connector_output": update_connector_output,
        "get_kv_connector_stats": get_kv_connector_stats,
        "shutdown": shutdown,
        "has_pending_push_work": has_pending_push_work,
        "has_pending_block_frees": has_pending_block_frees,
        "__doc__": (
            "Plugin-side HiSparse connector: the scheduler role is live (metadata/"
            "scheduler shell), the worker data path is P3."
        ),
        # MultiConnector requires every child to request the same KV layout; the
        # bench/offload children use LBHNC, and this connector does not interpret
        # the layout itself, so defer to theirs.
        "get_required_kvcache_layout": classmethod(
            lambda cls, vllm_config: "LBHNC"
        ),
    }
    for base in bases:
        for name in getattr(base, "__abstractmethods__", ()):  # abstract stubs
            if name in namespace:
                continue
            value = getattr(base, name, None)
            if isinstance(value, classmethod):
                namespace[name] = classmethod(_stub(name))
            elif isinstance(value, staticmethod):
                namespace[name] = staticmethod(_stub(name))
            else:
                namespace[name] = _stub(name)
    return type("HiSparseConnector", bases or (object,), namespace)


HiSparseConnector = _make_connector_class()


__all__ = [
    "HiSparseConnectorMetadata",
    "HiSparseConnectorWorkerMetadata",
    "HiSparseConnectorScheduler",
    "HiSparseConnector",
]
