# SPDX-License-Identifier: Apache-2.0
"""Private physical slots for an exclusively owned EP8 MLA decode index group."""

import os


def admit(impl, group_cls, meta, rows, heads, extra_cls):
    group = getattr(impl, "index_group", None)
    return (
        getattr(impl, "_ep8_slots", False)
        and impl._hcu_ops is not None
        and type(rows) is int
        and rows in range(6, 49, 6)
        and (
            (heads == 64 and impl._hcu_d_swa_k512) or (heads == 32 and impl._hcu_d_h32)
        )
        and impl.kv_cache_dtype == "fp8_ds_mla"
        and impl.dcp_world_size == 1
        and type(group) is group_cls
        and impl.index_group_index == 0
        and group.num_layers == 1
        and group.has_indexer
        and not impl.need_to_return_lse_for_decode
        and not impl._hcu_use_resident_hisparse
        and meta.block_size in (64, 128, 256)
        and meta.num_decode_tokens == rows == meta.num_actual_tokens
        and isinstance(meta.fp8_extra_metadata, extra_cls)
        and getattr(meta, "compact_prefill", None) is None
    )


_noted = set()


def run(impl, query, cache, indices, meta, extra_cls, pages_view):
    import torch

    if (
        not query.is_cuda
        or query.ndim != 3
        or not torch.cuda.is_current_stream_capturing()
    ):
        return None
    from vllm.forward_context import in_piecewise_cudagraph
    from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroup

    n, h, _ = query.shape
    if (
        not admit(impl, SparseMLAIndexGroup, meta, n, h, extra_cls)
        or in_piecewise_cudagraph()
    ):
        return None
    table = meta.block_table
    req = meta.req_id_per_token[:n]
    if not (
        indices.shape == (n, 2048)
        and indices.is_contiguous()
        and req.shape == (n,)
        and req.is_contiguous()
        and table.ndim == 2
        and table.shape[0] > 0
        and table.shape[1] > 0
        and table.stride(1) == 1
        and table.stride(0) >= table.shape[1]
        and table.stride(0) * table.shape[0] < 2**31
        and all(
            t.dtype == torch.int32 and t.device == query.device
            for t in (table, req, indices)
        )
    ):
        return None
    pages, stride = pages_view(cache, meta.block_size)
    if stride is None:
        stride = meta.block_size
    if stride < meta.block_size or stride % 64 or stride * cache.shape[0] >= 2**31:
        return None
    q = query.unsqueeze(0)
    logical = indices.unsqueeze(0)
    if h == 64 and impl._use_window_fp8_prefix(q, pages, logical):
        width = 512
    elif h == 32 and impl._use_fp8_small_heads(q, pages, logical):
        width = 2048
    else:
        return None
    from vllm.utils.torch_utils import current_stream

    from .ep8_slot_op import map_slots

    # Keep the producer dependency on exactly the stream doing the conversion.
    current_stream().wait_event(impl.index_group.logical_topk_ready)
    private = map_slots(indices, req, table, meta.block_size, stride, width)
    result, _ = impl._fp8_flash_mla_kernel(
        q, pages, logical, meta.fp8_extra_metadata, owned_slots=private
    )
    marker = (os.getpid(), n, width)
    if marker not in _noted:
        _noted.add(marker)
        print("EP8_OWNED_SLOTS", *marker, flush=True)
    return result.squeeze(0), None
