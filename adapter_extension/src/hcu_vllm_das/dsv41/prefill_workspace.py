# SPDX-License-Identifier: Apache-2.0
"""Reuse one KV source's prepared BF16 rows across its consecutive PCP layers."""
import copy
from contextvars import ContextVar
from functools import cache
from types import FunctionType

import torch
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.amd import rocm

from ..dsa_prefill_pages import active_prefill_pages
from .sparse_kv_dequant import (
    can_defer_sparse_dequant,
    sparse_dequant_enabled,
    try_sparse_dequant_compressed,
)

# A rank keeps only the current source and the current scheduler step.
_BUDGET = 768 * 1024**2
_scope = ContextVar('dsv41_prepared_kv', default=None)
_sparse_scope = ContextVar('dsv41_sparse_kv_pending', default=None)


def trim_empty_edges(plan, offsets):
    """Drop segments with no queries without splitting a live sparse-attention call."""
    result = []
    for start, end, compressed, width in plan:
        while start < end and offsets[start] == offsets[start + 1]:
            start += 1
        while start < end and offsets[end] == offsets[end - 1]:
            end -= 1
        if start < end:
            result.append((start, end, compressed, width))
    return result


class _Source:
    def __init__(self, prefix, tensor, ctx):
        self.prefix = prefix
        self.tensor = tensor
        self.context = ctx
        self.buffers = {}
        self.used = 0
        self._selector_epoch = None

    def bind_selectors(self, batch):
        # A KV source can outlive several index sources. Keep only the
        # publication identity, never its selector tensors or metadata.
        epoch = batch.epoch if batch is not None else None
        if epoch is self._selector_epoch:
            return
        if self._selector_epoch is not None:
            for key in tuple(self.buffers):
                if key[0] == 'sparse':
                    self.used -= self.buffers.pop(key)[0].nbytes
        self._selector_epoch = epoch


class _ChunkReads:
    def __init__(self, source, lengths, ratio):
        self.source = source
        self.lengths = lengths
        self.ratio = ratio
        self.buffer = None
        self.chunks = ()
        self.index = 0
        self.pending_compressed = None
        self.pending_swa = None


class _SparsePending:
    def __init__(self):
        self.compressed = None
        self.swa = None


def _alloc_source_buffer(source, out, key):
    import os
    size = out.numel() * out.element_size()
    raw = os.environ.get('HCU_DSV41_PREFILL_KV_BUDGET_MB')
    try:
        budget = max(0, int(raw)) * 1024**2 if raw else 2 * _BUDGET
    except ValueError:
        budget = 2 * _BUDGET
    if not budget or size > budget - source.used:
        return None, 0
    # Existing sources may predate this policy. Avoid retaining selector objects.
    if not hasattr(source, 'blocked_keys'):
        source.blocked_keys = set()
    if key in source.blocked_keys:
        return None, 0
    if out.is_cuda:
        free, _ = torch.cuda.mem_get_info(out.device)
        # Large contiguous requests cannot count on fragmented allocator slack.
        # Suppress retries for this source and block-table layout only.
        if size > _BUDGET:
            if free < size + 2 * _BUDGET:
                source.blocked_keys.add(key)
                return None, 0
        elif free < size + _BUDGET:
            cached = max(0, torch.cuda.memory_reserved(out.device)
                         - torch.cuda.memory_allocated(out.device))
            if free + cached < size + _BUDGET:
                return None, 0
    try:
        return torch.empty_like(out, memory_format=torch.contiguous_format), size
    except torch.OutOfMemoryError:
        source.blocked_keys.add(key)
        return None, 0


def _gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
            use_fnuz=False, max_gather_len=None):
    state = _scope.get()
    original = rocm.dequantize_and_gather_k_cache
    if gather_lens is None and offset == 0 and not use_fnuz and max_gather_len is not None:
        source = state.source
        if state.index == 0:
            # Reclaim the previous batch before any chunk competes for space.
            source.bind_selectors(_selector_context().get())
        start, end, _, _ = state.chunks[state.index]
        state.index += 1
        key = (block_table.data_ptr(), block_table.stride(), tuple(block_table.shape),
               state.lengths[start:end], state.ratio, tuple(out.shape), block_size)
        entry = source.buffers.get(key)
        if entry is not None:
            state.buffer = entry[0]
            state.pending_compressed = None
            state.pending_swa = None
            return
        if can_defer_sparse_dequant(out, k_cache, seq_lens, block_table, block_size, max_gather_len):
            state.buffer = None
            state.pending_compressed = (
                out, k_cache, seq_lens, block_table, block_size, max_gather_len, key
            )
            state.pending_swa = None
            return
        buf, size = _alloc_source_buffer(source, out, key)
        if buf is not None:
            original(buf, k_cache, seq_lens, gather_lens, block_table, block_size,
                     offset, use_fnuz, max_gather_len)
            # Retain the block-table view while its address identifies the layout.
            source.buffers[key] = (buf, block_table)
            source.used += size
            state.buffer = buf
            return
        state.buffer = None
    elif state.pending_compressed is not None:
        state.pending_swa = (
            out, k_cache, seq_lens, gather_lens, block_table, block_size,
            offset, use_fnuz, max_gather_len,
        )
        return
    target = state.buffer if state.buffer is not None else out
    return original(target, k_cache, seq_lens, gather_lens, block_table, block_size,
                    offset, use_fnuz, max_gather_len)


def _flush_prepared_pending(state, combined_indices, combined_lens, topk, selector_id=None):
    pending = state.pending_compressed
    if pending is None:
        return
    state.pending_compressed = None
    swa = state.pending_swa
    state.pending_swa = None
    out, k_cache, seq_lens, block_table, block_size, max_gather_len, dense_key = pending
    original = rocm.dequantize_and_gather_k_cache
    source = state.source
    sparse_key = ('sparse', dense_key, selector_id) if selector_id is not None else None
    entry = source.buffers.get(sparse_key) if sparse_key is not None else None
    if entry is not None:
        state.buffer = entry[0]
    else:
        has_batch = _selector_context().get() is not None
        if has_batch:
            buf, size = _alloc_source_buffer(source, out, dense_key)
        else:
            buf, size = None, 0
        target = buf if buf is not None else out
        # A temporary selector will be rebuilt next layer. Only a fully
        # populated buffer can be reused without the exact selector. If the
        # buffer cannot fit, keep the sparse operation on Core's workspace.
        prefer_dense = buf is not None and sparse_key is None
        used_sparse = not prefer_dense and try_sparse_dequant_compressed(
            target, k_cache, seq_lens, block_table, block_size, max_gather_len,
            combined_indices, combined_lens, topk,
        )
        if not used_sparse:
            if not has_batch:
                buf, size = _alloc_source_buffer(source, out, dense_key)
                target = buf if buf is not None else out
            original(target, k_cache, seq_lens, None, block_table, block_size,
                     0, False, max_gather_len)
        if buf is not None:
            key = sparse_key if used_sparse else dense_key
            source.buffers[key] = (buf, block_table)
            source.used += size
        state.buffer = buf
    if swa is not None:
        swa_out, swa_cache, swa_seq, swa_gather, swa_table, swa_bs, swa_off, swa_fnuz, swa_max = swa
        swa_target = state.buffer if state.buffer is not None else swa_out
        original(swa_target, swa_cache, swa_seq, swa_gather, swa_table, swa_bs,
                 swa_off, swa_fnuz, swa_max)


def _prepared_combine_selectors(topk_indices, query_start_loc, seq_lens, gather_lens,
                                window_size, compress_ratio, topk, M, N):
    selectors, selector_id = _select_chunk(
        topk_indices, query_start_loc, seq_lens, gather_lens,
        window_size, compress_ratio, topk, M, N,
    )
    state = _scope.get()
    if state is not None and state.pending_compressed is not None:
        _flush_prepared_pending(state, *selectors, topk, selector_id)
    return selectors


def _sparse_gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
                   use_fnuz=False, max_gather_len=None):
    pending = _sparse_scope.get()
    original = rocm.dequantize_and_gather_k_cache
    if pending is not None:
        if gather_lens is None and offset == 0 and not use_fnuz and max_gather_len is not None:
            if can_defer_sparse_dequant(out, k_cache, seq_lens, block_table, block_size, max_gather_len):
                pending.compressed = (out, k_cache, seq_lens, block_table, block_size, max_gather_len)
                pending.swa = None
                return
        elif pending.compressed is not None:
            pending.swa = (
                out, k_cache, seq_lens, gather_lens, block_table, block_size,
                offset, use_fnuz, max_gather_len,
            )
            return
    return original(out, k_cache, seq_lens, gather_lens, block_table, block_size,
                    offset, use_fnuz, max_gather_len)


def _sparse_combine(topk_indices, query_start_loc, seq_lens, gather_lens,
                    window_size, compress_ratio, topk, M, N):
    indices, lengths = _combine_selectors(
        topk_indices, query_start_loc, seq_lens, gather_lens,
        window_size, compress_ratio, topk, M, N,
    )
    pending = _sparse_scope.get()
    if pending is not None and pending.compressed is not None:
        comp = pending.compressed
        swa = pending.swa
        pending.compressed = None
        pending.swa = None
        out, k_cache, comp_seq, block_table, block_size, max_gather_len = comp
        if not try_sparse_dequant_compressed(
            out, k_cache, comp_seq, block_table, block_size, max_gather_len,
            indices, lengths, topk,
        ):
            rocm.dequantize_and_gather_k_cache(
                out, k_cache, comp_seq, None, block_table, block_size,
                0, False, max_gather_len,
            )
        if swa is not None:
            rocm.dequantize_and_gather_k_cache(*swa)
    return indices, lengths


@cache
def _sparse_reader(native):
    names = set(native.__code__.co_names)
    if not {'dequantize_and_gather_k_cache', 'combine_topk_swa_indices'} <= names:
        return None
    bindings = dict(
        native.__globals__,
        dequantize_and_gather_k_cache=_sparse_gather,
        combine_topk_swa_indices=_sparse_combine,
    )
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


def _attention(*args, **kwargs):
    state = _scope.get()
    if state.buffer is not None:
        kwargs['kv'] = state.buffer.view(-1, 1, state.buffer.shape[-1])
    return rocm.rocm_sparse_attn_prefill(*args, **kwargs)

@cache
def _native_reader():
    # Specialize only the owned call site. Other consumers of the Core gather
    # continue to receive a fully initialized dense output buffer.
    native = rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill
    names = set(native.__code__.co_names)
    if not {'get_prefill_chunk_plan', 'dequantize_and_gather_k_cache',
            'combine_topk_swa_indices', 'rocm_sparse_attn_prefill'} <= names:
        return None
    bindings = dict(
        native.__globals__,
        dequantize_and_gather_k_cache=_gather,
        combine_topk_swa_indices=_prepared_combine_selectors,
        rocm_sparse_attn_prefill=_attention,
    )
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


class _SelectorBatch:
    budget = 16 * 1024**2

    def __init__(self, context, source, metadata, topk, stream, layer_id):
        self.epoch = object()
        self.context = context
        self.source = source
        self.metadata = metadata
        self.topk = topk
        self.stream = stream
        self.layer_id = layer_id
        self.chunks = {}
        self.bytes = 0


@cache
def _selector_context():
    return ContextVar('dsv41_prefill_selectors', default=None)


def _reused_prefill_selectors():
    """Witness a skipped fill and selector launch."""


def _combine_selectors(topk_indices, query_start_loc, seq_lens, gather_lens,
                       window_size, compress_ratio, topk, M, N):
    selectors, _ = _select_chunk(
        topk_indices, query_start_loc, seq_lens, gather_lens,
        window_size, compress_ratio, topk, M, N,
    )
    return selectors


def _select_chunk(topk_indices, query_start_loc, seq_lens, gather_lens,
                  window_size, compress_ratio, topk, M, N):
    """Return Core's selector pair and a reuse identity only for cached chunks."""
    from vllm.models.deepseek_v41.common.ops.cache_utils import combine_topk_swa_indices

    batch = _selector_context().get()
    if batch is None:
        return combine_topk_swa_indices(
            topk_indices, query_start_loc, seq_lens, gather_lens,
            window_size, compress_ratio, topk, M, N), None
    # The admitted Core reader slices all four inputs from the same metadata
    # and the shared indexer's published buffer. Offsets identify each chunk.
    key = (query_start_loc.storage_offset(), seq_lens.storage_offset(),
           gather_lens.storage_offset(), topk_indices.storage_offset(),
           seq_lens.numel(), topk_indices.shape, window_size, compress_ratio, topk, M, N)
    if key in batch.chunks:
        _reused_prefill_selectors()
        return batch.chunks[key]
    indices, lengths = combine_topk_swa_indices(
        topk_indices, query_start_loc, seq_lens, gather_lens,
        window_size, compress_ratio, topk, M, N)
    size = indices.nbytes + lengths.nbytes
    if indices.numel() and size <= batch.budget - batch.bytes:
        # Only the batch owns these tensors. A unique token prevents address
        # reuse across index sources without pinning selectors in the KV cache.
        batch.chunks[key] = ((indices, lengths), object())
        batch.bytes += size
        return batch.chunks[key]
    return (indices, lengths), None


@cache
def _selector_reader(native):
    bindings = dict(native.__globals__, combine_topk_swa_indices=_combine_selectors)
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


@cache
def _selector_device(device):
    return (device.type == 'cuda' and torch.version.hip is not None
            and torch.cuda.get_device_properties(device).gcnArchName.split(':', 1)[0] == 'gfx938')


def _invalidate_selectors(pages):
    pages.prefill_selectors = None
    # An ineligible layer may never enter the prepared reader.
    if pages.prepared_kv_source is not None:
        pages.prepared_kv_source.bind_selectors(None)


def _selector_batch(layer, stock, pages, q, compressed, metadata, swa_metadata, mxfp8_out):
    if pages is None:
        return None
    if layer.is_index_source:
        # The indexer can write through a kernel without bumping Tensor._version.
        _invalidate_selectors(pages)
    if (compressed is None or metadata is None or mxfp8_out is not None
            or layer._use_aiter_sparse_mla or not layer.use_pcp
            or swa_metadata.num_decodes or swa_metadata.num_prefill_tokens <= 0
            or q.ndim != 3 or q.shape[1:] != (64, 512) or q.dtype != torch.bfloat16
            or not _selector_device(q.device) or torch.cuda.is_current_stream_capturing()):
        return None

    from hcu_adapter.bridges import vllm_flashmla
    from vllm.models.deepseek_v41.common.ops.cache_utils import combine_topk_swa_indices

    native = getattr(stock, '__func__', None)
    if (native is not rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill
            or native.__globals__.get('combine_topk_swa_indices') is not combine_topk_swa_indices
            or type(swa_metadata) is not rocm.DeepseekV41ROCMAiterSparseSWAMetadata
            or getattr(vllm_flashmla._publication, 'replacement', None) is not rocm.rocm_sparse_attn_prefill):
        return None

    context = get_forward_context()
    stream = torch.cuda.current_stream(q.device)
    source = layer._index_source_prefix
    topk = layer.topk_indices_buffer
    if layer.is_index_source:
        if source != layer.prefix or topk is None:
            return None
    else:
        batch = getattr(pages, 'prefill_selectors', None)
        if (batch is None or batch.context is not context or batch.source != source
                or batch.topk is not topk or batch.stream != stream
                or batch.layer_id >= layer.layer_id):
            _invalidate_selectors(pages)
            return None
        if batch.metadata is swa_metadata:
            batch.layer_id = layer.layer_id
            return batch
        # Bounded replay gives the first layer its own SWA window. The TopK
        # publication is still live, but the combined rows depend on the view.
        _invalidate_selectors(pages)
    batch = pages.prefill_selectors = _SelectorBatch(
        context, source, swa_metadata, topk, stream, layer.layer_id)
    return batch


def layer_split_prefill(layer, stock, q, positions, compressed, swa, output,
                        metadata, swa_metadata, mxfp8_out):
    batch = _selector_batch(layer, stock, active_prefill_pages(), q, compressed,
                            metadata, swa_metadata, mxfp8_out)
    scope = _selector_context()
    token = scope.set(batch) if batch is not None or scope.get() is not None else None
    try:
        if try_prepared_prefill(layer, q, positions, compressed, swa, output,
                                metadata, swa_metadata, mxfp8_out):
            return
        native = getattr(stock, '__func__', None)
        if (sparse_dequant_enabled()
                and compressed is not None and metadata is not None
                and not layer._use_aiter_sparse_mla and mxfp8_out is None
                and swa_metadata.num_prefill_tokens > 0
                and native is rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill):
            reader = _sparse_reader(native)
            if reader is not None:
                sparse_token = _sparse_scope.set(_SparsePending())
                try:
                    return reader(
                        layer, q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out
                    )
                finally:
                    _sparse_scope.reset(sparse_token)
        if batch is not None:
            return _selector_reader(stock.__func__)(
                layer, q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out)
        return stock(q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out)
    finally:
        if token is not None:
            scope.reset(token)


def try_prepared_prefill(layer, q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out):
    pages = active_prefill_pages()
    if (pages is None or not (pages.has_cached_prefix or pages.transport_only)
            or compressed is None or metadata is None or layer._use_aiter_sparse_mla
            or mxfp8_out is not None or swa_metadata.num_prefill_tokens <= 0):
        return False
    prefix = layer.compressed_cache_prefix
    # Adjacent layers can reuse the BF16 rows while they still see the source
    # installed in this step's receive buffer, including for continued chunks.
    if not pages.ready(prefix):
        return False
    native = _native_reader()
    if native is None:
        return False
    ctx = get_forward_context().attn_metadata
    old = pages.prepared_kv_source
    if (old is None or layer.is_kv_source or old.context is not ctx
            or old.prefix != prefix or old.tensor.data_ptr() != compressed.data_ptr()):
        old = pages.prepared_kv_source = _Source(prefix, compressed, ctx)
    lengths = tuple(swa_metadata.prefill_seq_lens_cpu.tolist())
    state = _ChunkReads(old, lengths, layer.compress_ratio)
    first = swa_metadata.num_decodes
    offsets = swa_metadata.query_start_loc_cpu[first:first + len(lengths) + 1].tolist()
    local = copy.copy(swa_metadata)
    def plan(**kwargs):
        chunks = trim_empty_edges(swa_metadata.get_prefill_chunk_plan(**kwargs), offsets)
        state.chunks = chunks
        return chunks
    local.get_prefill_chunk_plan = plan
    token = _scope.set(state)
    try:
        native(layer, q, positions, compressed, swa, output, metadata, local, mxfp8_out)
    finally:
        _scope.reset(token)
    return True
