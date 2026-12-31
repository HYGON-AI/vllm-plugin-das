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

# A rank keeps only the current source and the current scheduler step.
_BUDGET = 768 * 1024**2
_scope = ContextVar('dsv41_prepared_kv', default=None)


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


class _ChunkReads:
    def __init__(self, source, lengths, ratio):
        self.source = source
        self.lengths = lengths
        self.ratio = ratio
        self.buffer = None
        self.chunks = ()
        self.index = 0


def _gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
            use_fnuz=False, max_gather_len=None):
    state = _scope.get()
    original = rocm.dequantize_and_gather_k_cache
    if gather_lens is None and offset == 0 and not use_fnuz and max_gather_len is not None:
        start, end, _, _ = state.chunks[state.index]
        state.index += 1
        source = state.source
        key = (block_table.data_ptr(), block_table.stride(), tuple(block_table.shape),
               state.lengths[start:end], state.ratio, tuple(out.shape), block_size)
        entry = source.buffers.get(key)
        if entry is not None:
            state.buffer = entry[0]
            return
        size = out.numel() * out.element_size()
        if size <= _BUDGET - source.used:
            try:
                buf = torch.empty_like(out, memory_format=torch.contiguous_format)
            except torch.OutOfMemoryError:
                buf = None
            if buf is not None:
                original(buf, k_cache, seq_lens, gather_lens, block_table, block_size,
                         offset, use_fnuz, max_gather_len)
                # Retain the block-table view while its address identifies the layout.
                source.buffers[key] = (buf, block_table)
                source.used += size
                state.buffer = buf
                return
        state.buffer = None
    target = state.buffer if state.buffer is not None else out
    return original(target, k_cache, seq_lens, gather_lens, block_table, block_size,
                    offset, use_fnuz, max_gather_len)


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
    if not {'get_prefill_chunk_plan', 'dequantize_and_gather_k_cache', 'rocm_sparse_attn_prefill'} <= names:
        return None
    bindings = dict(native.__globals__, dequantize_and_gather_k_cache=_gather,
                    rocm_sparse_attn_prefill=_attention)
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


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
