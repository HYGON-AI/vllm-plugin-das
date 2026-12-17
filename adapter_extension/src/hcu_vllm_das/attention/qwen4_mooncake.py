# SPDX-License-Identifier: Apache-2.0
"""D-side Mooncake receiver for Qwen4's HiSparse GPU mirrors."""

import logging

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector as _MooncakeConnector,
)

logger = logging.getLogger("vllm.hcu_qwen4_hisparse")


class MooncakeConnector(_MooncakeConnector):
    """Publish completed RDMA writes before Core can schedule the first decode."""

    def __init__(self, vllm_config, role, kv_cache_config):
        options = (vllm_config.additional_config or {}).get("hcu_qwen4_hisparse")
        if (vllm_config.kv_transfer_config.kv_role != "kv_consumer"
                or not options or "resident_size" in options):
            raise ValueError("Qwen4 Mooncake requires a HiSparse mirror on the consumer")
        super().__init__(vllm_config, role, kv_cache_config)
        self._pending = {}
        self._mirrors = {}
        self._reported = False

    def register_kv_caches(self, kv_caches):
        if self._pending:
            raise RuntimeError("Cannot replace Qwen4 caches during a Mooncake receive")
        if len(self._kv_cache_config.kv_cache_groups) <= 1:
            raise ValueError("Qwen4 Mooncake requires hybrid request-level failure reporting")
        groups = self._kv_cache_config.transfer_group_index_by_layer
        layers = self._vllm_config.compilation_config.static_forward_context
        mirrors = {}
        bindings = []
        for name, layer in layers.items():
            host = getattr(getattr(layer, "impl", None), "_hcu_hisparse", None)
            if host is None:
                continue
            if host.resident_size or name not in groups or name not in kv_caches:
                raise ValueError(f"Missing transferable Qwen4 GPU mirror for {name}")
            mirrors.setdefault(groups[name], []).append(host)
            bindings.append((host, kv_caches[name]))
        if not mirrors:
            raise ValueError("No Qwen4 HiSparse mirrors registered for Mooncake")
        super().register_kv_caches(kv_caches)
        # Eager V2 can receive before any local forward. Registration is the
        # only quiescent boundary where a still-live GPU tensor may be replaced.
        for host, cache in bindings:
            host.bind(cache, from_registration=True)
        self._mirrors = mirrors

    def start_load_kv(self, forward_context, **kwargs):
        # The receiver thread may mutate pull metadata immediately after dispatch.
        for pulls in self._connector_metadata.reqs_to_recv.values():
            for req_id, pull in pulls.items():
                if not any(pull.local_block_ids):  # release-only message
                    continue
                if req_id in self._pending:
                    raise RuntimeError("Overlapping Mooncake loads for one Qwen4 request")
                self._pending[req_id] = {
                    group: tuple(pull.local_block_ids[group]) for group in self._mirrors
                }
        super().start_load_kv(forward_context, **kwargs)

    def get_transfer_results(self, finished_req_ids):
        result = super().get_transfer_results(finished_req_ids)
        if result.finished_recving or result.failed_recving:
            self._publish_received(result.finished_recving, result.failed_recving)
        return result

    def _publish_received(self, received, failed):
        ready = {}
        # Core drains failures separately from completions. A failed pull
        # may still have peer tasks in flight. Keep an empty entry until
        # the last peer completes, never publishing the partial writes.
        for req_id in failed:
            if req_id in self._pending:
                self._pending[req_id] = {}
        for req_id in received:
            blocks = self._pending.pop(req_id, None)
            if blocks is None:
                raise RuntimeError("Missing Qwen4 destination blocks for Mooncake receive")
            for group, ids in blocks.items():
                ready.setdefault(group, set()).update(ids)
        # Metadata uses manager blocks, not kernel pages. Local prefix hits
        # are absent and must keep their existing hot mappings.
        for group, ids in ready.items():
            if not ids:
                continue
            cfg = self._kv_cache_config
            size = cfg.transfer_groups[group].kv_cache_spec.block_size
            if min(ids) < 0 or max(ids) >= cfg.num_blocks:
                raise ValueError("Mooncake destination block out of range")
            caches = []
            for host in self._mirrors[group]:
                cache = host.bound_cache() if host.host is not None else None
                if cache is None or cache.shape[0] * host.page < cfg.num_blocks * size:
                    raise RuntimeError("Qwen4 Mooncake GPU mirror is not bound")
                caches.append((host, cache))
            # Cap temporary packed rows even when many long requests finish
            # together. One 1120-row manager block occupies 1.09 MiB.
            device = caches[0][1].device
            pages = torch.tensor(sorted(ids), device=device)
            offsets = torch.arange(size, device=device)
            for chunk in pages.split(max(1, 32768 // size)):
                slots = (chunk[:, None] * size + offsets).flatten()
                for host, cache in caches:
                    host.publish(cache, slots)
            if not self._reported:
                logger.info("Qwen4 HiSparse mirrored %d received Mooncake blocks "
                            "for %d QSA layers", len(ids), len(self._mirrors[group]))
                self._reported = True
