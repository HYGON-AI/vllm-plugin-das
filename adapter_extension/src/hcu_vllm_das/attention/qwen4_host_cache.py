# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 QSA host-backed decode for the HCU V2 runner."""

import logging
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import wraps
from itertools import pairwise
from threading import BoundedSemaphore
from types import SimpleNamespace

import torch

from .qwen4_hisparse import QsaPhysicalReader

logger = logging.getLogger("vllm.hcu_qwen4_hisparse")
_PAGE = 64
_TOPK = 2051
_WIDTH = 1024
_MAX_STAGED_TOKENS = 256 * 1024

# One lazy worker serializes receipts across layers without stalling inference.
_REPORTS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qsa-gather")


class _GatherReceipt:
    """Keep only the layer name and CPU counters alive while waiting for DMA."""

    def __init__(self, layer_name):
        self.layer_name = layer_name
        self.reported = False
        # Allow a final snapshot while a zero-miss prefill is in flight.
        self.pending = BoundedSemaphore(2)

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
        finally:
            self.pending.release()


def geometry(config, dtype, options):
    if not isinstance(options, dict) or set(options) not in (
        {"device_buffer_size"}, {"device_buffer_size", "mirror_layers"},
        {"device_buffer_size", "resident_size", "offload_layers"},
    ):
        raise ValueError("hcu_qwen4_hisparse requires device_buffer_size")
    if not getattr(config, "use_v2_model_runner", True):
        raise ValueError("Qwen4 HiSparse requires the V2 runner")
    parallel = config.parallel_config
    if (dtype != "fp8_e5m2" or parallel.tensor_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1):
        raise ValueError("Qwen4 HCU HiSparse requires local TP1 FP8 E5M2 QSA")
    if getattr(config, "kv_transfer_config", None) is not None:
        raise ValueError("Qwen4 HiSparse requires local KV")
    if any(getattr(parallel, name, 1) != 1 for name in (
        "prefill_context_parallel_size", "decode_context_parallel_size",
    )):
        raise ValueError("Qwen4 HiSparse requires local context")
    if getattr(getattr(config, "attention_config", None), "hisparse_config", None):
        raise ValueError("Cannot combine Qwen4 and native HiSparse")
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
    # A depth override can leave the checkpoint's longer layer_types intact.
    depth = getattr(config, "num_hidden_layers", None)
    if depth is None:
        depth = len(types)
    if type(depth) is not int or depth <= 0:
        raise ValueError(f"{key} requires a positive num_hidden_layers")
    limit = min(depth, len(types))
    if (not isinstance(selected, list) or not selected
            or any(type(i) is not int or not 0 <= i < limit
                   or types[i] not in ("qwen_sparse_attention", "indexed_attention")
                   for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(
            f"{key} must name distinct QSA target layers in [0, {limit}), got {selected!r}"
        )
    return layer_id in selected


class _PromptStage:
    """One prompt, shared by sequential QSA layers. Never used by decode."""

    def __init__(self, device, pages, page):
        self.rows = torch.empty((pages * page, _WIDTH), dtype=torch.uint8, device=device)
        self.table = torch.arange(pages, dtype=torch.int32, device=device)[None, :]
        self.stream = None
        logger.info("Qwen4 HiSparse reserved %d shared prefill pages (%d rows)",
                    pages, pages * page)

    def available(self):
        if torch.cuda.is_current_stream_capturing():
            return False
        stream = torch.cuda.current_stream(self.rows.device)
        if self.stream is None:
            self.stream = stream
        return self.stream == stream


def install_sleep_restore():
    """Restore weight-pool indices only after Core has remapped their storage."""
    from vllm.v1.worker.gpu_worker import Worker

    wake = Worker.wake_up
    if getattr(wake, "_hcu_qsa_restore", False):
        return

    @wraps(wake)
    def wake_up(self, tags=None):
        result = wake(self, tags)
        if tags is not None and "weights" not in tags:
            return result
        restored = False
        for layer in self.model_runner.compilation_config.static_forward_context.values():
            host = getattr(getattr(layer, "impl", None), "_hcu_hisparse", None)
            if isinstance(host, QsaHostCache):
                host.restore_after_wake()
                restored = True
        if restored:
            self.synchronize_device()
        return result

    wake_up._hcu_qsa_restore = True
    Worker.wake_up = wake_up


class QsaHostCache:
    """Resident prefill pages and a physical-slot keyed decode LRU.

    Core owns block numbering and whole-page prefix reuse. In resident mode
    the pinned store owns the packed rows. The GPU tensor has disjoint LRU
    and prefill regions, both addressable by the same physical FP8 reader.
    """

    overflow = None

    def __init__(self, requests, capacity, rows_per_request, device, resident_size=0):
        from hcu_adapter.kernels.hisparse import ensure_hisparse_ops

        ensure_hisparse_ops()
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

    @torch.inference_mode()
    def restore_after_wake(self):
        # Level 2 discards the weights pool, including hot KV and routing
        # tensors allocated during model construction. Keep graph addresses.
        torch.arange(1, self.start, out=self.table.view(-1))
        torch.arange(self.state.numel(), out=self.state)
        self.lru.copy_(torch.arange(self.capacity, dtype=self.lru.dtype, device=self.lru.device))
        torch.arange(self.reader.table.numel(), out=self.reader.table.view(-1))
        self.reader.requests.zero_()
        self.mapped.fill_(-1)
        self.stats.zero_()
        if self.host is not None:
            self.write_clock.zero_()
            self.written.zero_()
            self.checked.zero_()
        if hasattr(self, "tags"):
            self.tags.fill_(-1)
        if self.overflow is not None:
            table = self.overflow.table
            torch.arange(table.numel(), out=table.view(-1))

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
        if not receipt.pending.acquire(blocking=False):
            return
        try:
            if torch.cuda.is_current_stream_capturing():
                receipt.pending.release()
                return
            snapshot = torch.empty_like(self.stats, device="cpu", pin_memory=True)
            snapshot.copy_(self.stats, non_blocking=True)
            ready = torch.cuda.current_stream(self.stats.device).record_event()
            reports.submit(receipt.finish, ready, snapshot)
        except Exception as exc:
            # submit() can enqueue the pinned snapshot before Thread.start()
            # fails. Drop pending diagnostics and stop retrying across layers.
            _REPORTS = None
            reports.shutdown(wait=False, cancel_futures=True)
            logger.warning(
                "Disabling Qwen4 HiSparse gather logs in this worker after "
                "snapshot or submission failed on %s: %s", receipt.layer_name, exc,
            )

    def offload_spec(self, spec, max_model_len=0):
        # Core still schedules one manager block per logical page. Keep a
        # single state for the allocator and never scatter KV into that view.
        if spec.tokens_per_state != 1 or spec.page_size_padded is not None:
            raise ValueError("Expected an unpadded token-wise QSA cache")
        self.logical_page = spec.block_size
        # Core asks for specs before determining the GPU KV budget. Reserve
        # once here, never grow a workspace during serving or graph capture.
        page = self.logical_page
        limit = min(max_model_len, _MAX_STAGED_TOKENS)
        pages = (limit + page - 1) // page
        if self.resident_size and pages * page > self.state.numel() * self.resident_size:
            from vllm.v1.worker import workspace

            if workspace.is_workspace_manager_initialized():
                manager = workspace.current_workspace_manager()
                reserve = getattr(manager, "get_persistent_resource", None)
                if reserve is not None and not manager.is_locked():
                    device = self.hot.device
                    self.overflow = reserve(
                        (_PromptStage, device, pages, page),
                        lambda: _PromptStage(device, pages, page),
                    )
        return replace(spec, tokens_per_state=spec.block_size)

    def mapped_views(self):
        return self.alias[:-1].view(-1, self.page, 2, 512).chunk(2, -1)

    def _prefer_mapped(self, length, query_rows):
        # A cold stage copies whole pages. After a prefix hit the reader
        # needs at most one TopK per *new* row, regardless of prefix length.
        # Use CPU bounds only; checking device tags here would synchronize.
        pages = (length + self.page - 1) // self.page
        return type(query_rows) is int and 0 < query_rows * _TOPK < pages * self.page

    def split_prefill(self, layer, metadata, n):
        """Reserve staging for a long prompt instead of replicating its width."""
        nr = metadata.block_table.shape[0]
        width = (metadata.max_seq_len + self.page - 1) // self.page
        if nr <= 1:
            return None
        side = layer.indexer._metadata()
        if side is None or side[0].num_actual_tokens != n:
            return None
        split = getattr(side[0], "_hcu_hisparse_split", None)
        if split is None:
            return None
        first, offsets = split
        if (first + len(offsets) != nr + 1 or offsets[-1] != n
                or offsets[0] > self.max_rows):
            return None
        bounds = getattr(side[0], "_hcu_prefill_bounds", ())
        capacity = self.tags.numel()
        if self.overflow is not None:
            capacity = max(capacity, self.overflow.table.numel())
        if len(bounds) != nr - first:
            return None
        # Even when the batch fits, isolate sparse tails so they cannot
        # evict a full stage or force unrelated prompts onto host reads.
        has_tail = False
        for length, (start, end) in zip(bounds, pairwise(offsets), strict=True):
            if not 0 < end - start <= length <= metadata.block_table.shape[1] * self.page:
                return None
            if self._prefer_mapped(length, end - start):
                has_tail = True
            elif length > capacity * self.page:
                return None
        if not has_tail and nr * width <= self.tags.numel():
            return None
        return first, offsets, bounds

    def prefill(self, metadata, first_request=0, end_request=None, *,
                seq_bound=None, query_rows=None):
        from .qwen4_stage import stage_rows

        table = metadata.block_table
        if first_request or end_request is not None:
            table = table[first_request:end_request]
        nr = table.shape[0]
        length = metadata.max_seq_len if seq_bound is None else seq_bound
        # In an unsplit batch the two maxima may belong to different requests.
        if nr == 1:
            if query_rows is None:
                query_rows = getattr(metadata, "max_query_len", 0)
            if self._prefer_mapped(length, query_rows):
                return *self.mapped_views(), table
        width = (length + self.page - 1) // self.page
        # Borrow idle request slots for long prefills. Tags describe physical
        # stage pages, so decode can still check its original fixed layout.
        columns = max(width, self.columns)
        pages = nr * columns
        if not 0 < width <= table.shape[1]:
            return *self.mapped_views(), table
        if pages > self.tags.numel():
            stage = self.overflow
            if (nr != 1 or stage is None or width > stage.table.numel()
                    or not stage.available()):
                return *self.mapped_views(), table
            # The preceding reader has finished on this stream. The scratch
            # may contain a different layer's KV: refresh every valid page,
            # and leave the persistent resident tags and rows untouched.
            remap = stage.table[:, :width]
            ids = table[:, :width].long()
            valid = remap * self.page < metadata.seq_lens[first_request, None]
            valid &= (ids >= 0) & (ids < self.version.numel() - 1)
            stage_rows(self.alias, stage.rows, ids, valid, self.page, width)
            return *stage.rows.view(-1, self.page, 2, 512).chunk(2, -1), remap
        tags = self.tags.view(-1)[:pages].view(nr, columns)[:, :width]
        remap = self.remap.view(-1)[:pages].view(nr, columns)
        ids = table[:, :width].long()
        valid = self.col[:width] * self.page < metadata.seq_lens[first_request:first_request + nr, None]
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
        from .qwen4_stage import MAPPING_TILE

        # Slot stamps must survive arbitrary idle periods and advance on replay.
        # A page stamp alone would also evict unchanged rows on every append.
        tiles = (self.capacity + MAPPING_TILE - 1) // MAPPING_TILE
        self.write_clock = torch.zeros(1, device=cache.device, dtype=torch.int64)
        self.written = torch.zeros(self.host.shape[0], device=cache.device, dtype=torch.int64)
        self.checked = torch.zeros((self.state.numel(), tiles), device=cache.device,
                                   dtype=torch.int64)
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
        # No scan on writes. Inactive states must still observe this write on
        # their next resolve, even after another request has reused the page.
        self.write_clock.add_(1)
        self.written.scatter_(0, indices.long(), self.write_clock.expand_as(indices))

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
        from .qwen4_stage import expire_active

        expire_active(self.mapped, self.written, self.checked, self.write_clock, ids)
        ops.hisparse_resolve_residency(
            self.host, self.hot, self.table, logical, slots, self.mapped, self.lru,
            self.state, self.capacity, self.rows_per_request * _TOPK, None, None,
            physical, _PAGE, ids, table, self.page, None, counts, src, dst, copies,
            resident, _PAGE if resident is not None else 0, 0,
        )
        ops.hisparse_gather_compact(self.host, self.hot, src, dst, copies)
        self.stats[0].add_(copies.sum())
        self.stats[1].add_(counts.sum())
        return physical
