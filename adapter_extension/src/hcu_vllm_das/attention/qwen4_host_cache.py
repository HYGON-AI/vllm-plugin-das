# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 QSA host-backed decode for the HCU V2 runner."""

import logging
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import torch

from .qwen4_hisparse import QsaPhysicalReader

logger = logging.getLogger("vllm.hcu_qwen4_hisparse")
_PAGE = 64
_TOPK = 2051
_WIDTH = 1024

# One lazy worker serializes receipts across layers without stalling inference.
_REPORTS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qsa-gather")


class _GatherReceipt:
    """Keep only the layer name and CPU counters alive while waiting for DMA."""

    def __init__(self, layer_name):
        self.layer_name = layer_name
        self.reported = False

    def finish(self, ready, snapshot):
        try:
            ready.synchronize()
            if self.reported:
                return
            misses, selected = snapshot.tolist()
            if misses:
                self.reported = True
                logger.info(
                    "Qwen4 HiSparse decode gathered %d host rows for %d selections on %s",
                    misses, selected, self.layer_name,
                )
        except Exception:
            logger.exception("Failed to read Qwen4 HiSparse statistics for %s", self.layer_name)


def geometry(config, dtype, options):
    if not isinstance(options, dict) or set(options) not in (
        {"device_buffer_size"}, {"device_buffer_size", "mirror_layers"},
        {"device_buffer_size", "resident_size", "offload_layers"},
    ):
        raise ValueError("hcu_qwen4_hisparse requires device_buffer_size")
    parallel = config.parallel_config
    if (dtype != "fp8_e5m2" or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1):
        raise ValueError("Qwen4 HCU HiSparse requires local TP1 FP8 E5M2 QSA")
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is not None and not (
        getattr(transfer, "kv_role", None) == "kv_consumer"
        and getattr(transfer, "kv_connector", None) == "MooncakeConnector"
        and getattr(transfer, "kv_connector_module_path", None)
        == "hcu_vllm_das.attention.qwen4_mooncake"
        and "resident_size" not in options
    ):
        raise ValueError(
            "Qwen4 HiSparse requires local KV or the Qwen4 Mooncake "
            "kv_consumer with mirrored GPU pages"
        )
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


def select_layer(options, config, layer_id):
    key = "mirror_layers" if "mirror_layers" in options else "offload_layers"
    if key not in options:
        return True
    if key == "offload_layers":
        size = options["resident_size"]
        if type(size) is not int or size < _PAGE or size % _PAGE:
            raise ValueError("resident_size must be a positive multiple of 64")
    selected = options[key]
    types = config.layer_types
    if (not isinstance(selected, list) or not selected
            or any(type(i) is not int or not 0 <= i < len(types)
                   or types[i] != "indexed_attention" for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(f"{key} must name distinct QSA target layers")
    return layer_id in selected


class QsaHostCache:
    """Resident prefill pages and a physical-slot keyed decode LRU.

    Core owns block numbering and whole-page prefix reuse. In resident mode
    the pinned store owns the packed rows. The GPU tensor has disjoint LRU
    and prefill regions, both addressable by the same physical FP8 reader.
    """

    def __init__(self, requests, capacity, rows_per_request, device, resident_size=0):
        from hcu_adapter.kernels.hisparse import select_hisparse_resolver

        self.resolve_op = select_hisparse_resolver(device, capacity, _TOPK, rows_per_request)
        self.capacity = capacity
        self.rows_per_request = rows_per_request
        self.max_rows = requests * rows_per_request
        self.host = None
        pages = requests * (capacity // _PAGE)
        self.resident_size = resident_size
        self.start = pages + 1
        total = self.start + requests * (resident_size // _PAGE)
        self.hot = torch.empty((total, _PAGE, _WIDTH), device=device, dtype=torch.uint8)
        view = SimpleNamespace(attention_cache=self.hot, block_size=_PAGE)
        self.reader = QsaPhysicalReader(view, self.max_rows, 2, "fp8_e5m2")
        self.table = torch.arange(1, pages + 1, device=device, dtype=torch.int32).view(requests, -1)
        self.state = torch.arange(requests, device=device, dtype=torch.int32)
        self.lru = torch.arange(capacity, device=device, dtype=torch.int16).repeat(requests, 1)
        self.mapped = torch.full((requests, capacity), -1, device=device, dtype=torch.int32)
        self.stats = torch.zeros(2, device=device, dtype=torch.int64)
        self.receipt = None

    def begin_serving(self, layer_name):
        self.receipt = _GatherReceipt(layer_name)
        self.stats.zero_()
        self.mapped.fill_(-1)

    def report_once(self):
        global _REPORTS
        reports = _REPORTS
        receipt = self.receipt
        if reports is None or receipt is None or receipt.reported:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        # Each prefill owns its snapshot. An earlier zero snapshot can still
        # be in flight when the last prefill observes graph-replayed misses.
        snapshot = torch.empty_like(self.stats, device="cpu", pin_memory=True)
        snapshot.copy_(self.stats, non_blocking=True)
        ready = torch.cuda.current_stream(self.stats.device).record_event()
        try:
            reports.submit(receipt.finish, ready, snapshot)
        except (RuntimeError, OSError) as exc:
            # submit() can enqueue the pinned snapshot before Thread.start()
            # fails. Drop pending diagnostics and stop retrying across layers.
            _REPORTS = None
            reports.shutdown(wait=False, cancel_futures=True)
            logger.warning(
                "Disabling Qwen4 HiSparse gather logs in this worker after "
                "submission failed on %s: %s", receipt.layer_name, exc,
            )

    def offload_spec(self, spec):
        # Core still schedules one manager block per logical page. Keep a
        # single state for the allocator and never scatter KV into that view.
        if spec.tokens_per_state != 1 or spec.page_size_padded is not None:
            raise ValueError("Expected an unpadded token-wise QSA cache")
        self.logical_page = spec.block_size
        return replace(spec, tokens_per_state=spec.block_size)

    def mapped_views(self):
        return self.alias[:-1].view(-1, self.page, 2, 512).chunk(2, -1)

    def prefill_slices(self, metadata, indexer, start):
        """Reuse one resident pool only when the full table would spill."""
        layout = getattr(indexer, "_hcu_prefill_split", None)
        if layout is None:
            return ()
        first, offsets, bounds = layout
        nr, columns = metadata.block_table.shape
        capacity = self.tags.numel()
        width = (indexer.max_seq_len + self.page - 1) // self.page
        if (nr * width <= capacity or first + len(bounds) != nr
                or len(offsets) != len(bounds) + 1 or offsets[0] != start
                or offsets[-1] != metadata.num_actual_tokens
                or indexer.seq_lens.shape[0] < nr):
            return ()
        slices = []
        for i, length in enumerate(bounds):
            lo, hi = offsets[i:i + 2]
            if not 0 < hi - lo <= length <= min(columns, capacity) * self.page:
                return ()
            request = first + i
            view = SimpleNamespace(
                block_table=metadata.block_table[request:request + 1],
                seq_lens=indexer.seq_lens[request:request + 1],
                max_seq_len=length,
            )
            slices.append((request, slice(lo - start, hi - start), view))
        return slices

    def prefill(self, metadata, *, indexer=None):
        from .qwen4_stage import stage_rows

        table = metadata.block_table
        nr = table.shape[0]
        # Core 0.36 exposes lengths only on the raw indexer. Its circular
        # block table must never replace the main attention page addresses.
        bounds = metadata if indexer is None else indexer
        lengths = getattr(bounds, "seq_lens", None)
        width = (getattr(bounds, "max_seq_len", 0) + self.page - 1) // self.page
        # Borrow idle request slots for long prefills. Tags describe physical
        # stage pages, so decode can still check its original fixed layout.
        columns = max(width, self.columns)
        pages = nr * columns
        if (not 0 < width <= table.shape[1] or pages > self.tags.numel()
                or lengths is None or lengths.shape[0] < nr):
            return *self.mapped_views(), table
        tags = self.tags.view(-1)[:pages].view(nr, columns)[:, :width]
        remap = self.remap.view(-1)[:pages].view(nr, columns)
        ids = table[:, :width].long()
        valid = self.col[:width] * self.page < lengths[:nr, None]
        valid &= (ids >= 0) & (ids < self.version.numel() - 1)
        keys = self.version[ids.clamp(0, self.version.numel() - 1)]
        changed = (keys != tags) & valid
        stage_rows(self.alias, self.stage, ids, changed, self.page, columns)
        tags.copy_(torch.where(valid, keys, tags))
        return *self.stage.view(-1, self.page, 2, 512).chunk(2, -1), remap

    def resident_table(self, table):
        # Manager blocks may straddle a 64-row hot page. Both endpoints
        # must still map to the same versions used by the prefill copy.
        nr = table.shape[0]
        width = min(self.columns, table.shape[1])
        ids = table[:, :width].long()
        match = self.tags[:nr, :width] == self.version[ids.clamp(0, self.version.numel() - 1)]
        match &= (ids >= 0) & (ids < self.version.numel() - 1)
        size = width * self.page // _PAGE
        valid = match[:, self.first[:size]] & match[:, self.last[:size]]
        return torch.where(valid, self.resident[:nr, :size], 0).contiguous()

    def bind(self, cache, *, from_registration=False):
        from hcu_adapter.infra.mapped_host_dtk import (
            _engram_registered_device_ptr,
            _wrap_mapped_host_as_cuda_tensor,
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
            if self.bound_cache() is not None and not from_registration:
                raise RuntimeError("Qwen4 HiSparse cannot replace a live cache")
            torch.cuda.current_stream().synchronize()
            self.mapped.fill_(-1)
            self.stats.zero_()
            if self.receipt is not None:
                self.receipt = _GatherReceipt(self.receipt.layer_name)
        self.bound_cache = weakref.ref(cache)
        if hasattr(self, "logical_page"):
            if page != 1:
                raise RuntimeError(f"Unexpected QSA host descriptor {cache.shape}")
            page = self.logical_page
        self.page = page
        if self.resident_size:
            self.columns = self.resident_size // page
            if not self.columns or self.resident_size % page or page < _PAGE:
                raise ValueError("resident_size must align to the final QSA page")
            device = cache.device
            nr = self.state.numel()
            self.stage = self.hot[self.start:].view(-1, _WIDTH)
            self.tags = torch.full((nr, self.columns), -1, dtype=torch.int64, device=device)
            self.version = torch.arange(blocks + 1, dtype=torch.int64, device=device)
            self.col = torch.arange(nr * self.columns, device=device)
            self.remap = torch.arange(nr * self.columns, dtype=torch.int32,
                                      device=device).view(nr, -1)
            self.resident = torch.arange(self.start, self.hot.shape[0], dtype=torch.int32,
                                         device=device).view(nr, -1)
            offsets = torch.arange(self.resident_size // _PAGE, device=device) * _PAGE
            self.first = offsets // page
            self.last = (offsets + _PAGE - 1) // page
        self.host = torch.empty((blocks * page + 1, _WIDTH), device="cpu",
                                dtype=torch.uint8, pin_memory=True)
        alias, self.holder = _wrap_mapped_host_as_cuda_tensor(
            _engram_registered_device_ptr(self.host.data_ptr()), self.host.shape,
            torch.int8, cache.device,
        )
        self.alias = alias.view(torch.uint8)
        self.dirty = torch.zeros(self.host.shape[0], device=cache.device, dtype=torch.bool)
        logger.info(
            "Qwen4 HiSparse bound %d pinned rows, %d hot and %d resident rows per request",
            self.host.shape[0] - 1, self.capacity, self.resident_size,
        )

    def publish(self, cache, slots):
        self.bind(cache)
        safe = slots.clamp_min(0)
        packed = cache[safe // self.page, :, safe % self.page, :]
        indices = torch.where(slots >= 0, slots, self.host.shape[0] - 1)
        self.alias.index_copy_(0, indices, packed.reshape(-1, _WIDTH))
        self.invalidate(slots)

    def invalidate(self, slots):
        self.valid = slots >= 0
        indices = torch.where(self.valid, slots, self.host.shape[0] - 1)
        if self.resident_size:
            # version % len(version) is the physical block. Advances on
            # speculative replacements and on reuse by a different request.
            # The final entry receives padded writes only.
            pages = (indices // self.page).long()
            self.version.index_add_(0, pages, torch.full_like(pages, self.version.numel()))
        # New writes can replace speculative rows and recycled prefix pages.
        # Invalidate matching physical slots across *all* request states.
        self.dirty.index_fill_(0, indices, True)
        self.mapped.masked_fill_(self.dirty[self.mapped], -1)
        self.dirty.index_fill_(0, indices, False)

    def decode(self, query, logical, ids, table, out, k_scale, v_scale):
        physical = self.resolve(query.shape[0], logical, ids, table)
        self.reader.read(query, physical, out, k_scale, v_scale)

    def resolve(self, n, logical, ids, table):
        """Resolve only addresses so the caller can preserve its FP8 reader policy."""
        if (not 0 < n <= self.max_rows or logical.shape != (n, _TOPK)
                or ids.shape != (n,) or self.valid.numel() < n):
            raise ValueError("Invalid Qwen4 HiSparse decode mapping or selection")
        ids = torch.where(self.valid[:n], ids, -1).int().contiguous()
        physical, slots, src, dst = (
            torch.empty_like(logical, memory_format=torch.contiguous_format) for _ in range(4)
        )
        counts, copies = torch.empty_like(ids), torch.empty_like(ids)
        ops = torch.ops._C_cache_ops
        resident = self.resident_table(table) if self.resident_size else None
        self.resolve_op(
            self.host, self.hot, self.table, logical, slots, self.mapped, self.lru,
            self.state, self.capacity, self.rows_per_request * _TOPK,
            attention_indices=physical, attention_block_stride=_PAGE, request_ids=ids,
            host_block_table=table, host_block_size=self.page, valid_counts=counts,
            swap_host_physical_rows=src, swap_device_physical_rows=dst, swap_counts=copies,
            device_block_table=resident, device_block_size=_PAGE if resident is not None else 0,
        )
        ops.hisparse_gather_compact(self.host, self.hot, src, dst, copies)
        self.stats[0].add_(copies.sum())
        self.stats[1].add_(counts.sum())
        return physical
