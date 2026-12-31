# SPDX-License-Identifier: Apache-2.0
"""Connect the HCU expanded-token QSA indexer to Core's HiSparse owner."""

from dataclasses import replace
from functools import lru_cache
from math import gcd

import torch
from vllm.forward_context import get_forward_context
from vllm.models.qwen4_exp.nvidia.qsa_hisparse import (
    Qwen4ExpQSAHiSparseMetadataBuilder,
    build_qsa_hisparse_index_group,
)
from vllm.v1.kv_cache_interface import SparseCacheRole


@lru_cache(maxsize=None)
def _backend(base):
    class HiSparseBackend(base):
        @staticmethod
        def get_builder_cls():
            return Qwen4ExpQSAHiSparseMetadataBuilder

    return HiSparseBackend


def bind(layer, cfg, model):
    from .hisparse_group import build_index_group

    ratio = model.indexer_compress_ratio
    group = build_index_group(
        build_qsa_hisparse_index_group, cfg, layer.indexer.output_width,
        model.indexer_budget // ratio, ratio,
        row_width=layer.num_kv_heads * 2 * layer.head_dim,
        kv_cache_dtype=layer.kv_cache_dtype,
        device=layer.topk_indices_buffer.device,
    )
    if group is None or group.logical_topk_indices.shape[1] != layer.indexer.output_width:
        raise ValueError("HiSparse and QSA index widths differ")
    layer.index_group = group
    layer.hisparse_cache = group.cache(0)
    layer.attn_backend = _backend(layer.attn_backend)
    # The fused prepare writes directly into the ordinary request cache.
    layer.use_fused_qsa_prepare = False


def sparse_spec(layer, config):
    return replace(config, spec=replace(
        config.spec, cache_role=SparseCacheRole.SPARSE,
        topk_buffer_width=layer.indexer.output_width, is_index_group_leader=True,
    ))


def write(layer, key, value, slots, positions, writer):
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    main = metadata[layer.layer_name]
    layer.index_group.prepare_for_batch(0, main)
    handle = layer.hisparse_cache
    rows, slots, n = handle.write_target(main.num_actual_tokens, slots.shape[0])
    if n:
        view = rows.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim))
        writer(layer.impl, layer, key[:n], value[:n], view.transpose(1, 2),
               slots, positions=positions)
    handle.finish_kv_update()


def _identity(layer, rows, max_rows):
    # Keep tables scoped to the layer. Never export a capture-private buffer.
    blocks = rows.shape[0]
    cached = getattr(layer, "_hcu_physical_table", None)
    if cached is not None:
        table, requests = cached
        if table.device == rows.device and table.numel() == blocks and requests.numel() >= max_rows:
            return cached
    result = (
        torch.arange(blocks, dtype=torch.int32, device=rows.device).unsqueeze(0),
        torch.zeros(max_rows, dtype=torch.int32, device=rows.device),
    )
    if not rows.is_cuda or not torch.cuda.is_current_stream_capturing():
        layer._hcu_physical_table = result
    return result


def _physical_pages(rows):
    # Core physical indices already include inter-page padding. Express the
    # backing span as dense subpages so a paged reader cannot count it twice.
    blocks, size, width = rows.shape
    if min(blocks, size, width) <= 0 or rows.stride(1) != width or rows.stride(2) != 1:
        raise ValueError("Invalid HiSparse physical row layout")
    stride, remainder = divmod(rows.stride(0), width)
    if remainder or stride < size:
        raise ValueError("Invalid HiSparse physical row strides")
    if stride == size:
        return rows
    page = gcd(size, stride)
    count = ((blocks - 1) * stride + size) // page
    return rows.as_strided((count, page, width), (page * width, width, 1))


def attend(layer, query, meta, output, token_to_req):
    output.zero_()
    n = meta.num_actual_tokens
    if not n:
        return output
    d = meta.num_decode_tokens
    group = layer.index_group
    cache = layer.hisparse_cache
    runtime = cache.runtime
    selected = layer.topk_indices_buffer[:n]

    def read(start, end, rows, indices, table, requests):
        k, v = rows.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim)).chunk(2, -1)
        requests = requests[: end - start]
        if getattr(layer.impl, "_hcu_qsa_reader", None) is None:
            from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

            return qsa_sparse_paged_attention(
                query[start:end], k, v, indices, table, requests, out=output[start:end],
            )
        from .qwen4_qsa import read_fp8

        read_fp8(
            layer.impl, layer, query[start:end], k, v, indices, table, requests,
            meta, output[start:end], kv_cache_dtype=layer.kv_cache_dtype, row_offset=start,
        )

    if cache.all_context_pages_on_device and d < n:
        states = runtime.request_state_indices[token_to_req[:n]]
        read(0, n, cache.view.cache, selected, cache.block_table, states)
        return output
    if d:
        # HCU already returns expanded logical token positions, including -1 pads.
        logical = group.logical_topk_indices[:d]
        logical.copy_(selected[:d])
        group.set_logical_topk_ready(0)
        physical = group.convert_logical_to_physical_topk(
            0, logical, meta, block_stride_rows=None, return_valid_counts=False,
        )
        rows = _physical_pages(group.physical_kv_cache(0))
        table, requests = _identity(layer, rows, runtime.max_swap_rows)
        read(0, d, rows, physical, table, requests)
    if d < n:
        host = runtime.host_cache.view(-1, meta.block_size, runtime.row_width)
        rows, table, requests = group.stage_prefill_rows(0, host, meta)
        read(d, n, rows, selected[d:n], table, requests)
    return output
