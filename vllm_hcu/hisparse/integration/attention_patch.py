# SPDX-License-Identifier: Apache-2.0
"""CPU sparse-MLA argument preparation; no kernel or device execution installed."""
from dataclasses import dataclass

import torch

from ..decode_step import residency_enabled
from ..device_adapter import DeviceTensorPolicy, PackedRowLayout
from ..index_convert import logical_to_global_indices
from ..submission import Deferred


@dataclass(frozen=True)
class LayerInputs:
    cache: object
    indices: object
    global_ids: object = None
    valid_counts: object = None
    unique_rows: object = None


def _deferred(plan):
    blocked = getattr(plan, 'blocked_pages', None)
    if blocked:
        ids = tuple(sorted(blocked)) if isinstance(blocked, dict) else ()
        return Deferred('blocked_pages', ids, plan)
    return None


def prepare_layer(layout: PackedRowLayout, logical_topk_indices, req_id_per_token,
                  block_table, *, block_size, block_stride_rows=None,
                  seq_lens=None, host_source=None, residency_plan=None):
    """Convert logical positions then gather physical rows for one layer.

    HostRowSource IDs use the physical row address space of layout.row_cache,
    just like sparse_gather's registry. HostDeviceRowMap builds such sources.
    A null block cannot address a host page: its logical requirement must first
    be restored by the planner, which returns Deferred until that completes.
    """
    if not residency_enabled():
        return LayerInputs(layout, logical_topk_indices)
    deferred = _deferred(residency_plan)
    if deferred is not None:
        return deferred
    # Validate all tensor placement before conversion or a gather.
    for name, tensor in [('logical top-k', logical_topk_indices),
                         ('request indices', req_id_per_token), ('block table', block_table)]:
        DeviceTensorPolicy.require_cpu(tensor, name)
    if seq_lens is not None:
        DeviceTensorPolicy.require_cpu(seq_lens, 'sequence lengths')
    DeviceTensorPolicy.require_cpu(layout.pages, 'paged KV')
    DeviceTensorPolicy.require_cpu(layout.row_cache, 'KV rows')
    stride = layout.block_stride_rows if block_stride_rows is None else block_stride_rows
    if block_size != layout.block_size or stride != layout.block_stride_rows:
        raise ValueError('attention geometry disagrees with packed layout')
    ids, counts = logical_to_global_indices(
        logical_topk_indices.to('cpu'), req_id_per_token.to('cpu'), block_table.to('cpu'), block_size=block_size,
        block_stride_rows=stride, seq_lens=None if seq_lens is None else seq_lens.to('cpu'))
    ids, counts = ids.to(layout.pages.device), counts.to(layout.pages.device)
    cache, remapped, rows = layout.compact(ids, host_source)
    kernel_indices = torch.where(ids >= 0, remapped, -1)
    return LayerInputs(cache.view(-1, 1, layout.row_width), kernel_indices, ids, counts, rows)


def forward_hook(q, kv, indices, sm_scale, d_v=512, attn_sink=None,
                 topk_length=None, config=None, *, backend=None, inner,
                 layout=None, host_source=None, residency_plan=None, row_loader=None, layout_resolver=None, paged_row_loader=None, paged_stats=None):
    """Shape-compatible with the plugin flash_mla_sparse_fwd call site.

    Here indices are already physical (as at that call site). prepare_layer is
    the separate logical/block-table boundary. A CPU fake inner is required in
    tests. This function is not installed into the production kernel dispatcher.
    """
    if not residency_enabled():
        return inner(q, kv, indices, sm_scale, d_v=d_v, attn_sink=attn_sink,
                     topk_length=topk_length, config=config, backend=backend)
    deferred = _deferred(residency_plan)
    if deferred is not None:
        return deferred
    for name, tensor in [('query', q), ('KV', kv), ('indices', indices)]:
        DeviceTensorPolicy.require_cpu(tensor, name)
    for name, tensor in [('attention sink', attn_sink), ('top-k lengths', topk_length)]:
        if tensor is not None:
            DeviceTensorPolicy.require_cpu(tensor, name)
    if layout is None and layout_resolver is not None:
        layout = layout_resolver(kv)
    if layout is not None:
        DeviceTensorPolicy.require_cpu(layout.pages, 'paged KV')
        DeviceTensorPolicy.require_cpu(layout.row_cache, 'KV rows')
    if layout is None or kv.data_ptr() != layout.pages.data_ptr() or kv.dtype != layout.pages.dtype:
        raise ValueError('forward requires a matching explicit packed layout')
    normalized = torch.where(indices >= 0, indices, -1)
    if row_loader is not None:
        host_source = row_loader(torch.unique(normalized[normalized >= 0]))
    cache, remapped, _ = layout.compact(normalized, host_source)
    kernel_indices = torch.where(indices >= 0, remapped, -1)
    return inner(q, cache.view(-1, 1, layout.row_width), kernel_indices, sm_scale,
                 d_v=d_v, attn_sink=attn_sink, topk_length=topk_length,
                 config=config, backend=backend)


def prepare_group(layouts, logical_topk_indices, req_id_per_token, block_tables, *,
                  block_size, host_sources=None, residency_plan=None, seq_lens=None):
    """[T] Prepare every resident group, with one table/source per group."""
    if not residency_enabled():
        return layouts, logical_topk_indices
    deferred = _deferred(residency_plan)
    if deferred is not None:
        return deferred
    if not layouts or len(layouts) != len(block_tables):
        raise ValueError('one block table is required per group')
    sources = (None,) * len(layouts) if host_sources is None else host_sources
    if len(sources) != len(layouts):
        raise ValueError('one host source is required per group')
    return tuple(prepare_layer(layout, logical_topk_indices, req_id_per_token, table,
        block_size=block_size, host_source=source, residency_plan=residency_plan,
        seq_lens=seq_lens) for layout, table, source in zip(layouts, block_tables, sources))


def install_forward_hook(module, contexts):
    """[T] Install the exact sparse entry signature with per-KV CPU contexts.

    contexts maps a KV data pointer to keyword arguments for forward_hook.
    CUDA placement is rejected before a dispatch; this is not a device bypass.
    """
    if not residency_enabled():
        return False
    from functools import wraps
    original = module.flash_mla_sparse_fwd
    if getattr(original, '_hisparse_integration', False):
        return False
    @wraps(original)
    def wrapped(q, kv, indices, sm_scale, *args, **kwargs):
        context = contexts.get(kv.data_ptr())
        if context is None:
            raise ValueError('sparse forward has no registered residency context')
        return forward_hook(q, kv, indices, sm_scale, *args, inner=original, **kwargs, **context)
    wrapped._hisparse_integration = True
    module.flash_mla_sparse_fwd = wrapped
    return True


_LAYER_CONTEXTS = {}


def layer_context(kv):
    return _LAYER_CONTEXTS.get(kv.data_ptr())


def register_layer_context(kv, context):
    if context is None:
        _LAYER_CONTEXTS.pop(kv.data_ptr(), None)
    else:
        _LAYER_CONTEXTS[kv.data_ptr()] = context

def prepare_paged_decode(kv, indices, *, context=None):
    """Stage the selected FP8 paged rows through host memory before attention.

    Native FP8 indices are block_id * block_size + offset, NOT a flat storage
    stride. Keep that address space at this boundary even for mixed BLHNC pages.
    Transfers are synchronous; this eager torch path does not support capture.
    The engine-owned cache remains the write backing; compact scratch alone is
    bounded by the selected working set. It does not reduce engine allocation.
    """
    if not residency_enabled():
        return LayerInputs(kv, indices)
    from ..device_adapter import integer_tensor, synchronize_tensors
    DeviceTensorPolicy.require_cpu(kv, 'paged FP8 cache')
    integer_tensor(indices, 'physical top-k')
    if kv.ndim != 3 or kv.dtype not in (torch.uint8, torch.int8):
        raise ValueError(f'FP8 residency requires [blocks, block_size, packed_width] bytes; shape={tuple(kv.shape)}, dtype={kv.dtype}')
    context = layer_context(kv) if context is None else context
    if context is None or 'paged_row_loader' not in context:
        raise ValueError('FP8 decode has no registered paged residency source')
    plan = context.get('residency_plan')
    deferred = _deferred(plan)
    if deferred is not None:
        raise RuntimeError('FP8 decode cannot execute while residency transfers are blocked')
    valid = indices >= 0
    rows = torch.unique(indices[valid], sorted=True).long()
    if rows.numel() and int(rows[-1]) >= kv.shape[0] * kv.shape[1]:
        raise ValueError('FP8 physical row ID exceeds paged cache bounds')
    source = context['paged_row_loader'](rows,kv)
    found, values = source.fetch(rows)
    if not torch.equal(found, rows):
        raise RuntimeError('paged host source did not supply every selected row')
    size = kv.shape[1]
    count = max(size, ((rows.numel()+1+size-1)//size)*size)
    compact = kv.new_zeros((count, kv.shape[-1]))
    compact[:rows.numel()].copy_(values.to(kv.device, non_blocking=False))
    mapped = torch.full_like(indices, -1)
    mapped[valid] = torch.searchsorted(rows, indices[valid].long()).to(indices.dtype)
    synchronize_tensors(kv, compact)
    stats=context.setdefault('paged_stats',{})
    stats['calls']=stats.get('calls',0)+1
    stats['host_rows']=stats.get('host_rows',0)+rows.numel()
    stats['last_rows']=rows.numel()
    if rows.numel() and not stats.get('logged',False):
        stats['logged']=True
        import logging
        logging.getLogger(__name__).warning('HiSparse FP8 host-backed decode: shape=%s stride=%s selected_rows=%d compact_rows=%d host_fetch=True',tuple(kv.shape),kv.stride(),rows.numel(),count)
    return LayerInputs(compact.view(-1,size,kv.shape[-1]), mapped, indices, valid.sum(-1), rows)
