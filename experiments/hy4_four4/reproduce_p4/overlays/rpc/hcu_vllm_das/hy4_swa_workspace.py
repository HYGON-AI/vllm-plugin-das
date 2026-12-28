# SPDX-License-Identifier: Apache-2.0
"""Page-aligned KV windows for a qualified pure-prefill SWA batch.

Each PCP query segment keeps its own origin. The SWA indexer must subtract
that origin from valid indices; Core's workspace starts stay nonnegative.
This helper is not selected by any serving backend until separately enabled.
"""


def configure_window_workspace(builder, kv_cache_spec, config, device, *, layer_names=()):
    """Allocate stable origin storage only for the explicit SWA experiment."""
    import os
    mode = os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SWA_WINDOW_WORKSPACE', '0')
    if mode not in ('0', '1'):
        raise ValueError('SWA_WINDOW_WORKSPACE must be 0 or 1')
    builder._hcu_swa_origins_buffer = None
    if mode == '0' or not builder._window_owned_kv:
        return
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, get_kv_cache_spec_sliding_window
    window = get_kv_cache_spec_sliding_window(kv_cache_spec)
    if window is None and isinstance(kv_cache_spec, MLAAttentionSpec) and layer_names:
        # Core may promote SWA to full KV allocation, including while sizing
        # Graph memory. Allocation policy does not change the layer's window.
        # Require every exact layer to retain the actual SWA indexer contract;
        # a model-wide window attribute alone is insufficient for DSA layers.
        from .models.hy_v4_flash.swa import FlashWindowIndexer
        layers = getattr(getattr(config, 'compilation_config', None), 'static_forward_context', {})
        selected = [layers.get(name) for name in layer_names]
        if all(isinstance(getattr(layer, 'indexer', None), FlashWindowIndexer)
               and layer.indexer.window == 512 for layer in selected):
            window = 512
    if (not builder._hcu_pcp_bf16_prefill or not builder.use_pcp
            or builder.pcp_dcp_kv_gather or builder.use_hisparse
            or window != 512
            or kv_cache_spec.block_size not in (64, 256)):
        raise ValueError('SWA window workspace requires PCP BF16 prefill, window512/page64-or-256, without DCP/HiSparse; '
                         f'actual spec={kv_cache_spec!r}, window={window}, '
                         f'bf16={builder._hcu_pcp_bf16_prefill}, pcp={builder.use_pcp}, '
                         f'dcp={builder.pcp_dcp_kv_gather}, hisparse={builder.use_hisparse}')
    import torch
    scheduler = config.scheduler_config
    builder._hcu_swa_workspace_block_size = kv_cache_spec.block_size
    # Positive-query segments cannot exceed the token budget. Allow additional
    # decode/Graph padding rows while retaining one allocation across batches.
    capacity = (scheduler.max_num_batched_tokens
                + 2 * scheduler.max_num_seqs * config.parallel_config.prefill_context_parallel_size)
    builder._hcu_swa_origins_buffer = torch.zeros(capacity, device=device, dtype=torch.int32)


def publish_window_origins(builder, common, extra):
    """Keep captured indexer pointers valid, including native fallback steps."""
    buffer = getattr(builder, '_hcu_swa_origins_buffer', None)
    if buffer is None:
        return extra
    count = common.query_start_loc_cpu.numel() - 1
    if count < 0 or count > buffer.numel():
        raise ValueError('SWA origin capacity does not cover the metadata rows')
    origins = buffer[:count]
    selected = getattr(extra, 'hcu_swa_workspace_origins', None)
    if selected is None:
        origins.zero_()
    else:
        if selected.shape != origins.shape:
            raise ValueError('SWA origin rows differ from query segments')
        origins.copy_(selected)
    extra.hcu_swa_workspace_origins = origins
    return extra


def build_window_pure_prefill(builder, common, metadata, *, window=512, block_size=64):
    if (window != 512 or block_size not in (64, 256)
            or not getattr(builder, '_window_owned_kv', False)
            or not builder.use_pcp or builder.pcp_dcp_kv_gather or builder.use_hisparse
            or metadata.num_decodes != 0 or metadata.num_decode_tokens != 0
            or metadata.num_prefills <= 0 or common.num_actual_tokens <= 0
            or common.req_idx is None):
        return None
    import numpy as np
    import torch
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        FlashMLASparseMetadata, get_prefill_workspace_size,
    )
    from vllm.utils.torch_utils import async_tensor_h2d

    n = metadata.num_prefills
    lengths = common.seq_lens_cpu_upper_bound
    query_starts = common.query_start_loc_cpu
    if (lengths is None or lengths.device.type != 'cpu' or query_starts.device.type != 'cpu'
            or lengths.ndim != 1 or query_starts.ndim != 1
            or lengths.dtype not in (torch.int32,torch.int64)
            or query_starts.dtype not in (torch.int32,torch.int64)
            or lengths.numel() < n or query_starts.numel() != n + 1
            or len(common.req_idx) != n
            or common.block_table_tensor.ndim != 2 or common.block_table_tensor.shape[0] < n
            or common.block_table_tensor.dtype != torch.int32):
        return None
    ends = lengths[:n].numpy().astype(np.int64, copy=False)
    queries = query_starts.numpy().astype(np.int64, copy=False)
    qlens = np.diff(queries)
    if (queries[0] != 0 or queries[-1] != common.num_actual_tokens
            or np.any(qlens <= 0) or np.any(ends < qlens)):
        return None
    origins = np.maximum(0, ends - qlens - window + 1) // block_size * block_size
    rows = ends - origins
    total = int(rows.sum())
    if (total <= 0 or total >= int(ends.sum())
            or total > get_prefill_workspace_size(builder.vllm_config)
            or np.any((ends + block_size - 1) // block_size > common.block_table_tensor.shape[1])):
        return None
    max_pages = int(((rows + block_size - 1) // block_size).max())
    width = common.block_table_tensor.shape[1]
    columns = origins[:, None] // block_size + np.arange(max_pages)[None, :]
    # Padded columns are never gathered: starts and the total row extent bound
    # every entry. Keep even the unused table reads within the source tensor.
    flat_indices = np.arange(n)[:, None] * width + np.minimum(columns, width - 1)
    index = async_tensor_h2d(flat_indices.reshape(-1), device=builder.device, dtype=torch.long)
    tables = common.block_table_tensor[:n].reshape(-1).index_select(0, index).reshape(n, max_pages)
    starts_cpu = np.r_[0, np.cumsum(rows[:-1])].astype(np.int32)
    request_ids = np.repeat(np.arange(n, dtype=np.int32), qlens)
    starts = async_tensor_h2d(starts_cpu, device=builder.device, dtype=torch.int32)
    FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
    prefill = FP8Meta.Prefill(
        request_ids=async_tensor_h2d(request_ids, device=builder.device, dtype=torch.int32),
        workspace_starts=starts,
        chunks=[FP8Meta.Prefill.Chunk(
            tokens_slice=slice(0, common.num_actual_tokens), block_table=tables,
            req_start_idx=0, workspace_starts=starts, chunk_tot_seqlen=total,
            seq_lens=async_tensor_h2d(rows.astype(np.int32), device=builder.device, dtype=torch.int32))])
    result = FP8Meta(num_prefills=n, num_prefill_tokens=common.num_actual_tokens, prefill=prefill)
    result.hcu_swa_workspace_origins = async_tensor_h2d(
        origins.astype(np.int32), device=builder.device, dtype=torch.int32)
    return result
