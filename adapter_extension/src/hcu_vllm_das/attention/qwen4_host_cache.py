# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 QSA host-backed decode for the HCU V2 runner."""

import logging
import weakref
from types import SimpleNamespace

import torch

from .qwen4_hisparse import QsaPhysicalReader

logger = logging.getLogger("vllm.hcu_qwen4_hisparse")
_PAGE = 64
_TOPK = 2051
_WIDTH = 1024


def geometry(config, dtype, options):
    if not isinstance(options, dict) or set(options) != {"device_buffer_size"}:
        raise ValueError("hcu_qwen4_hisparse requires device_buffer_size")
    parallel = config.parallel_config
    if (dtype != "fp8_e5m2" or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or getattr(config, "kv_transfer_config", None) is not None):
        raise ValueError("Qwen4 HCU HiSparse requires local TP1 FP8 E5M2 QSA")
    cache = config.cache_config
    if cache.enable_prefix_caching and (
        cache.prefix_match_unit is not None or cache.enable_mamba_shared_prefix_checkpoint
    ):
        raise ValueError("Qwen4 HCU HiSparse requires whole-block prefix reuse")
    spec = config.speculative_config
    drafts = spec.num_speculative_tokens if spec else 0
    if not 0 <= drafts <= 3:
        raise ValueError("Qwen4 HCU HiSparse supports up to three draft tokens")
    capacity = options["device_buffer_size"]
    union = (drafts + 1) * _TOPK
    if (type(capacity) is not int or capacity % _PAGE
            or not union <= capacity <= 16384):
        raise ValueError(f"device_buffer_size must be a multiple of 64 in [{union}, 16384]")
    return config.scheduler_config.max_num_seqs, capacity, drafts + 1


class QsaHostCache:
    """Resident prefill pages and a physical-slot keyed decode LRU.

    Core owns the hybrid layout for mixed batches and prefix reuse. Its page
    numbers also index a pinned store. Pure decode reads only the hot pool.
    """

    def __init__(self, requests, capacity, rows_per_request, device):
        from hcu_adapter.kernels.hisparse import ensure_hisparse_ops

        ensure_hisparse_ops()
        self.capacity = capacity
        self.rows_per_request = rows_per_request
        self.max_rows = requests * rows_per_request
        self.host = None
        pages = requests * (capacity // _PAGE)
        self.hot = torch.empty((pages + 1, _PAGE, _WIDTH), device=device, dtype=torch.uint8)
        view = SimpleNamespace(attention_cache=self.hot, block_size=_PAGE)
        self.reader = QsaPhysicalReader(view, self.max_rows, 2, "fp8_e5m2")
        self.table = torch.arange(1, pages + 1, device=device, dtype=torch.int32).view(requests, -1)
        self.state = torch.arange(requests, device=device, dtype=torch.int32)
        self.lru = torch.arange(capacity, device=device, dtype=torch.int16).repeat(requests, 1)
        self.mapped = torch.full((requests, capacity), -1, device=device, dtype=torch.int32)
        self.stats = torch.zeros(2, device=device, dtype=torch.int64)
        self.reported = False
        self.layer_name = None
        self.snapshot = torch.empty(2, device="cpu", dtype=torch.int64, pin_memory=True)
        self.pending = None

    def begin_serving(self, layer_name):
        self.layer_name = layer_name
        self.stats.zero_()
        self.mapped.fill_(-1)

    def report_once(self):
        # A prefill following decode can observe graph-replayed device counters.
        # Avoid a host synchronization for each layer in a mixed batch.
        if self.layer_name is None or self.reported or torch.cuda.is_current_stream_capturing():
            return
        if self.pending is not None:
            if not self.pending.query():
                return
            misses, selected = self.snapshot.tolist()
            if misses:
                logger.info(
                    "Qwen4 HiSparse decode gathered %d host rows for %d selections on %s",
                    misses, selected, self.layer_name,
                )
                self.reported = True
                return
        self.snapshot.copy_(self.stats, non_blocking=True)
        self.pending = torch.cuda.current_stream().record_event()

    def bind(self, cache):
        from hcu_adapter.infra.mapped_host_dtk import (
            _engram_registered_device_ptr, _wrap_mapped_host_as_cuda_tensor,
        )

        blocks, heads, page, width = cache.shape
        if (heads, width) != (2, 512) or cache.dtype != torch.uint8:
            raise ValueError("Qwen4 HCU HiSparse requires two packed FP8 KV heads")
        if self.host is not None and self.bound_cache() is cache:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Qwen4 HiSparse must bind during graph warmup")
        if self.host is not None:
            # V2 discards its profiling graphs and installs a different KV
            # tensor for serving. No address, mapping or profiling counters
            # may cross that boundary, even if the allocator reuses an address.
            if self.bound_cache() is not None:
                raise RuntimeError("Qwen4 HiSparse cannot replace a live cache")
            torch.cuda.current_stream().synchronize()
            self.mapped.fill_(-1)
            self.stats.zero_()
            self.pending = None
            self.reported = False
        self.bound_cache = weakref.ref(cache)
        self.page = page
        self.host = torch.empty((blocks * page + 1, _WIDTH), device="cpu",
                                dtype=torch.uint8, pin_memory=True)
        alias, self.holder = _wrap_mapped_host_as_cuda_tensor(
            _engram_registered_device_ptr(self.host.data_ptr()), self.host.shape,
            torch.int8, cache.device,
        )
        self.alias = alias.view(torch.uint8)
        self.dirty = torch.zeros(self.host.shape[0], device=cache.device, dtype=torch.bool)
        logger.info("Qwen4 HiSparse bound %d pinned rows, %d hot rows per request",
                    self.host.shape[0] - 1, self.capacity)

    def publish(self, cache, slots):
        self.bind(cache)
        self.valid = slots >= 0
        safe = slots.clamp_min(0)
        packed = cache[safe // self.page, :, safe % self.page, :]
        indices = torch.where(self.valid, slots, self.host.shape[0] - 1)
        self.alias.index_copy_(0, indices, packed.reshape(-1, _WIDTH))
        # New writes can replace speculative rows and recycled prefix pages.
        # Invalidate matching physical slots across *all* request states.
        self.dirty.index_fill_(0, indices, True)
        self.mapped.masked_fill_(self.dirty[self.mapped], -1)
        self.dirty.index_fill_(0, indices, False)

    def decode(self, query, logical, ids, table, out, k_scale, v_scale):
        n = query.shape[0]
        if (not 0 < n <= self.max_rows or logical.shape != (n, _TOPK)
                or ids.shape != (n,) or self.valid.numel() < n):
            raise ValueError("Invalid Qwen4 HiSparse decode mapping or selection")
        ids = torch.where(self.valid[:n], ids, -1).int().contiguous()
        physical, slots, src, dst = (
            torch.empty_like(logical, memory_format=torch.contiguous_format) for _ in range(4)
        )
        counts, copies = torch.empty_like(ids), torch.empty_like(ids)
        ops = torch.ops._C_cache_ops
        ops.hisparse_resolve_residency(
            self.host, self.hot, self.table, logical, slots, self.mapped, self.lru,
            self.state, self.capacity, self.rows_per_request * _TOPK, None, None,
            physical, _PAGE, ids, table, self.page, None, counts, src, dst, copies,
            None, 0, 0,
        )
        ops.hisparse_gather_compact(self.host, self.hot, src, dst, copies)
        self.stats[0].add_(copies.sum())
        self.stats[1].add_(counts.sum())
        self.reader.read(query, physical, out, k_scale, v_scale)
