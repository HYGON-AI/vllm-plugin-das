# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One native MLA KV region per PCP request, shared by its query segments.

This coalesces adjacent segments of the SAME request. It does not infer shared
physical pages between different requests. Native gather, index conversion,
attention/sink kernels and the forward loop remain unchanged.
"""
from dataclasses import replace


def make_attention(*args, **kwargs):
    """Compose owned D576 attention, then select the optional workspace builder."""
    import os
    from hcu_adapter.infra.kill_switch import op_disabled
    from .hy4_d576_backend import make_attention as MLAAttention, wrap_backend

    mode = os.environ.get('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP', '0')
    if mode not in ('0', '1'):
        raise ValueError('VLLM_HCU_SPARSE_MLA_PREFILL_WORKSPACE_DEDUP must be 0 or 1')
    layer = MLAAttention(*args, **kwargs)
    if mode == '0' or op_disabled('hy4_prefill_workspace'):
        return layer
    from vllm.config import get_current_vllm_config
    parallel = get_current_vllm_config().parallel_config
    if parallel.prefill_context_parallel_size <= 1 or parallel.decode_context_parallel_size != 1:
        return layer
    # Only compose with the paired Adapter's actual sparse ABI owner. The
    # selected implementation and native cache-format canonicalization stay put.
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as adapter
    if (not issubclass(layer.attn_backend, adapter.HcuSparseFlashMLABackend)
            or layer.impl.kv_cache_dtype != 'fp8_ds_mla'):
        return layer
    from .hy4_prefill_backend import HcuHY4PCPWorkspaceBackend
    layer.attn_backend = (wrap_backend(HcuHY4PCPWorkspaceBackend)
                          if layer.attn_backend is not adapter.HcuSparseFlashMLABackend
                          else HcuHY4PCPWorkspaceBackend)
    return layer


def _coalescing_plan(builder, common, begin, count, *, native_chunks=None):
    """Plan on CPU before allocating or writing any replacement GPU metadata."""
    import numpy as np
    import torch
    from vllm.v1.attention.backends.mla.flashmla_sparse import get_prefill_workspace_size
    from vllm.v1.attention.backends.mla.sparse_utils import request_row_bounds
    from vllm.v1.attention.backends.utils import split_prefill_chunks

    end = begin + count
    ids = common.req_idx[begin:end]
    if len(ids) == 0 or len(ids) != count:
        return None
    # Nonadjacent repeats need query permutation; retain the native layout.
    runs = np.count_nonzero(np.r_[True, ids[1:] != ids[:-1]])
    if runs == len(ids) or runs != len(np.unique(ids)):
        return None
    lengths = common.seq_lens_cpu_upper_bound
    queries = common.query_start_loc_cpu
    if lengths is None or lengths.device.type != 'cpu' or queries.device.type != 'cpu':
        return None
    lengths = lengths[begin:end].numpy()
    queries = queries.numpy()
    bounds = request_row_bounds(ids)
    if any(int(queries[begin + hi]) <= int(queries[begin + lo])
           for lo, hi in zip(bounds[:-1], bounds[1:])):
        return None
    representatives = np.array([lo + np.argmax(lengths[lo:hi])
                                for lo, hi in zip(bounds[:-1], bounds[1:])])
    rows = lengths[representatives]
    if np.any(rows <= 0):
        return None
    capacity = get_prefill_workspace_size(builder.vllm_config)
    if np.any(rows > capacity):
        return None
    chunk_bounds = split_prefill_chunks(torch.from_numpy(rows), capacity)
    if native_chunks is None:
        native_count = len(split_prefill_chunks(torch.from_numpy(lengths), capacity))
        native_rows = int(lengths.sum())
    else:
        native_count = len(native_chunks)
        native_rows = sum(int(c.chunk_tot_seqlen) for c in native_chunks)
    # Preserve the existing cache/launch-count admission policy.
    if len(chunk_bounds) >= native_count:
        cache_bytes = getattr(builder, '_hcu_workspace_l2_bytes', 0)
        if cache_bytes <= 0 or native_rows * 576 * 2 <= cache_bytes:
            return None
    workspace_starts = np.zeros(len(rows), dtype=np.int32)
    request_ids = np.full(common.num_actual_tokens, -1, dtype=np.int32)
    for index, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        request_ids[int(queries[begin + lo]):int(queries[begin + hi])] = index
    for lo, hi in chunk_bounds:
        workspace_starts[lo + 1:hi] = np.cumsum(rows[lo:hi - 1])
    return representatives, rows, bounds, chunk_bounds, workspace_starts, request_ids, queries


def _materialize_prefill(builder, common, begin, count, plan):
    import torch
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata
    from vllm.utils.torch_utils import async_tensor_h2d

    representatives, rows, bounds, chunk_bounds, workspace_starts, request_ids, queries = plan
    indices = async_tensor_h2d(representatives, device=builder.device, dtype=torch.long)
    tables = common.block_table_tensor[begin:begin + count].index_select(0, indices)
    sequence_lengths = common.seq_lens[begin:begin + count].index_select(0, indices)
    starts = async_tensor_h2d(workspace_starts, device=builder.device, dtype=torch.int32)
    FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
    chunks = [FP8Meta.Prefill.Chunk(
        tokens_slice=slice(int(queries[begin + bounds[lo]]), int(queries[begin + bounds[hi]])),
        block_table=tables[lo:hi], req_start_idx=lo, workspace_starts=starts[lo:hi],
        chunk_tot_seqlen=int(rows[lo:hi].sum()), seq_lens=sequence_lengths[lo:hi])
        for lo, hi in chunk_bounds]
    return FP8Meta.Prefill(
        request_ids=async_tensor_h2d(request_ids, device=builder.device, dtype=torch.int32),
        workspace_starts=starts, chunks=chunks)


def _supported(builder, common):
    return (builder.use_pcp and not builder.pcp_dcp_kv_gather
            and not builder.use_hisparse and common.req_idx is not None)


def build_coalesced_pure_prefill(builder, common, metadata):
    """Avoid constructing and discarding the uncoalesced prefill metadata.

    Mixed decode/prefill and collective-padding decode rows use the established
    native-first path. A declined plan allocates no GPU buffers.
    """
    if (not _supported(builder, common) or metadata.num_decodes != 0
            or metadata.num_decode_tokens != 0 or metadata.num_prefills <= 0
            or common.num_actual_tokens <= 0):
        return None
    plan = _coalescing_plan(builder, common, 0, metadata.num_prefills)
    if plan is None:
        return None
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata

    result = FlashMLASparseMetadata.FP8SeparatePrefillDecode(
        num_prefills=metadata.num_prefills,
        num_prefill_tokens=common.num_actual_tokens,
        prefill=_materialize_prefill(builder, common, 0, metadata.num_prefills, plan))
    result.hcu_workspace_dedup = True
    return result


def coalesce_prefill(builder, common, extra, *, num_decode_rows=None):
    if (not _supported(builder, common) or extra.prefill is None
            or extra.num_prefill_tokens == 0):
        return extra
    # Collective padding can make the row count larger than active decodes.
    begin = extra.num_decodes if num_decode_rows is None else num_decode_rows
    plan = _coalescing_plan(builder, common, begin, extra.num_prefills,
                            native_chunks=extra.prefill.chunks)
    if plan is None:
        return extra
    result = replace(extra, prefill=_materialize_prefill(
        builder, common, begin, extra.num_prefills, plan))
    result.hcu_workspace_dedup = True
    return result
