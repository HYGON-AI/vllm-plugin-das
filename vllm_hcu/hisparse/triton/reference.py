# SPDX-License-Identifier: Apache-2.0
"""[T] In-place CPU twins of upstream csrc/hisparse_kernels.cu.

No GPU calls. Host/cache copies are byte preserving. Invalid host rows above
bounds zero a valid destination; negative source/destination rows skip it.
Invalidation accepts owned tensors instead of unsafe raw pointer arrays.
"""
import torch
from ..device_adapter import DeviceTensorPolicy, integer_tensor, _positive


def _cache(host, hot):
    DeviceTensorPolicy.require_cpu(host, 'host cache')
    DeviceTensorPolicy.require_cpu(hot, 'hot cache')
    if (host.ndim != 2 or hot.ndim != 3 or host.dtype != hot.dtype
            or host.shape[-1] != hot.shape[-1] or not host.is_contiguous()
            or hot.stride(2) != 1 or hot.stride(1) != hot.shape[-1]):
        raise ValueError('expected compatible host rows and paged hot cache')


def _plan(source, dest):
    integer_tensor(source); integer_tensor(dest)
    if source.ndim != 2 or dest.shape != source.shape:
        raise ValueError('row plans must be matching matrices')


def _copy(host, hot, source, dest, enabled):
    _cache(host, hot); _plan(source, dest)
    integer_tensor(enabled)
    if enabled.shape != source.shape:
        raise ValueError('copy mask shape mismatch')
    writes = []
    for s, d, use in zip(source.flatten().tolist(), dest.flatten().tolist(), enabled.flatten().tolist()):
        if not use or s < 0 or d < 0 or d >= hot.shape[0]*hot.shape[1]:
            continue
        value = host[s].clone() if s < host.shape[0] else torch.zeros_like(host[0]) if host.shape[0] else torch.zeros(host.shape[1],dtype=host.dtype)
        writes.append((d, value))
    if len({d for d, _ in writes}) != len(writes):
        raise ValueError('ambiguous duplicate destination rows')
    for d, value in writes:
        hot[d//hot.shape[1], d%hot.shape[1]].copy_(value)


def gather_plan(host_cache, hot_cache, global_indices, hot_indices, miss_mask):
    """[T] Copy only nonzero miss_mask entries; untouched hits remain unchanged."""
    _copy(host_cache, hot_cache, global_indices, hot_indices, miss_mask)


def gather_compact(host_cache, hot_cache, miss_global_indices, miss_hot_indices, miss_counts):
    """[T] Each row copies clamp(miss_count, 0, top_k) leading plan entries."""
    _plan(miss_global_indices, miss_hot_indices); integer_tensor(miss_counts)
    if miss_counts.ndim != 1 or miss_counts.numel() < miss_global_indices.shape[0]:
        raise ValueError('one miss count is required per query row')
    mask = torch.arange(miss_global_indices.shape[1])[None,:] < miss_counts[:miss_global_indices.shape[0],None]
    _copy(host_cache, hot_cache, miss_global_indices, miss_hot_indices, mask.int())


def invalidate_written_slots(device_global_indices, request_state_indices, req_id_per_token,
                             written_slots, num_state_rows, region_stride):
    """[T] Invalidate only the writer's persistent row, in every index group."""
    integer_tensor(device_global_indices); integer_tensor(request_state_indices)
    integer_tensor(req_id_per_token); integer_tensor(written_slots)
    if (device_global_indices.ndim != 3 or device_global_indices.shape[1:] != (num_state_rows,region_stride)
            or req_id_per_token.ndim != 1 or written_slots.shape != req_id_per_token.shape):
        raise ValueError('invalidation geometry mismatch')
    for req, slot in zip(req_id_per_token.tolist(), written_slots.tolist()):
        if not 0 <= req < request_state_indices.numel() or not 0 <= slot <= 2**31-1:
            continue
        row = int(request_state_indices[req])
        if 0 <= row < num_state_rows:
            values = device_global_indices[:, row]
            values[values == slot] = -1


def resolve_residency(host_cache, hot_cache, hot_block_table, global_indices, hot_indices,
                      device_global_indices, lru_slots, request_state_indices, region_stride,
                      max_union_rows, stats, attention_indices, attention_block_stride,
                      request_ids, source_block_table, source_block_size, valid_counts,
                      swap_host_physical_rows, swap_device_physical_rows, swap_counts,
                      resident_block_table, resident_block_size, num_valid_rows):
    """[T] Deterministic request-union resolver; emits swaps, never copies KV.

    LRU is oldest first. New misses use oldest non-hit slots in first-reference
    order; stale evictables, new misses, then existing hits form the next LRU.
    Speculative query rows for each request must be contiguous, as upstream.
    """
    _cache(host_cache,hot_cache); _plan(global_indices,hot_indices)
    for t in (hot_block_table, device_global_indices): integer_tensor(t)
    DeviceTensorPolicy.require_cpu(lru_slots,'LRU slots')
    if lru_slots.dtype not in (torch.int16,torch.int32,torch.int64) or lru_slots.ndim != 2:
        raise ValueError('invalid LRU tensor')
    for t in (request_state_indices, attention_indices, request_ids, source_block_table,
              valid_counts, swap_host_physical_rows, swap_device_physical_rows, swap_counts,
              resident_block_table, num_valid_rows):
        if t is not None: integer_tensor(t)
    # Upstream stores int16 LRU; integer_tensor deliberately covers public index
    # tensors only, so lru int16 is handled by a separate check below.
    n,k=global_indices.shape; slots=lru_slots.shape[1]
    if (region_stride != device_global_indices.shape[1] or slots > region_stride
            or not 1 <= max_union_rows <= slots or hot_block_table.ndim != 2):
        raise ValueError('invalid resolver geometry')
    if source_block_table is not None: _positive(source_block_size,'source block size')
    if resident_block_table is not None: _positive(resident_block_size,'resident block size')
    if attention_block_stride < hot_cache.shape[1]: raise ValueError('invalid attention stride')
    compact = (swap_host_physical_rows,swap_device_physical_rows,swap_counts)
    if any(t is None for t in compact) and not all(t is None for t in compact):
        raise ValueError('provide all compact swap tensors together')
    if compact[0] is not None:
        _plan(compact[0],compact[1])
        if compact[0].shape != global_indices.shape or compact[2].numel() < n: raise ValueError('swap shape mismatch')
    if attention_indices is not None and attention_indices.shape != global_indices.shape: raise ValueError('attention shape mismatch')
    if valid_counts is not None and valid_counts.shape != (n,): raise ValueError('valid count shape mismatch')
    if request_ids is not None and request_ids.shape != (n,): raise ValueError('request shape mismatch')
    if stats is not None:
        DeviceTensorPolicy.require_cpu(stats,'stats')
        if stats.shape != (2,) or stats.dtype not in (torch.int64,torch.uint64): raise ValueError('invalid stats')
    if not global_indices.numel(): return
    if num_valid_rows is not None and (num_valid_rows.numel()!=1 or request_ids is None):
        raise ValueError('valid-row scalar requires explicit request IDs')
    valid_n=n if num_valid_rows is None else max(0,min(n,int(num_valid_rows.item())))
    reqs=list(range(n)) if request_ids is None else request_ids.tolist()
    runs=[]; seen=set(); start=0
    while start<n:
        req=reqs[start] if start<valid_n else -1; end=start+1
        while end<valid_n and reqs[end]==req: end+=1
        if req>=0 and req in seen: raise ValueError('request query rows must be contiguous')
        if req>=0: seen.add(req)
        runs.append((start,end,req)); start=end
    outputs=torch.full_like(hot_indices,-1)
    new_dgi=device_global_indices.clone(); new_lru=lru_slots.clone()
    counts=torch.zeros(n,dtype=torch.int32); sh=torch.full_like(hot_indices,-1); sd=sh.clone(); sc=counts.clone()
    hits=misses=0
    for start,end,req in runs:
        row=req if request_state_indices is None else int(request_state_indices[req]) if 0<=req<request_state_indices.numel() else -1
        if not 0<=row<new_dgi.shape[0] or not 0<=req<hot_block_table.shape[0]: continue
        entries=[]; union=[]
        for q in range(start,end):
            for col,token in enumerate(global_indices[q].tolist()):
                g=token; resident=-1
                if source_block_table is not None:
                    page=token//source_block_size
                    block=int(source_block_table[req,page]) if token>=0 and req<source_block_table.shape[0] and page<source_block_table.shape[1] else 0
                    g=block*source_block_size+token%source_block_size if block>0 else -1
                    if resident_block_table is not None and token>=0:
                        p=token//resident_block_size
                        b=int(resident_block_table[row,p]) if row<resident_block_table.shape[0] and p<resident_block_table.shape[1] else 0
                        if b>0: resident=b*resident_block_size+token%resident_block_size
                if g>=host_cache.shape[0]: g=-1
                entries.append((q,col,g,resident))
                if resident>=0 or g>=0: counts[q]+=1
                if resident<0 and g>=0 and g not in union: union.append(g)
        if len(union)>max_union_rows: raise ValueError('host union exceeds hot capacity')
        order=new_lru[row].tolist()
        if sorted(order)!=list(range(slots)): raise ValueError('corrupt LRU permutation')
        hit_slots=[s for s in order if int(new_dgi[row,s]) in union]
        evict=[s for s in order if s not in hit_slots]
        mapping={int(new_dgi[row,s]):s for s in hit_slots}; loaded=[]; plans=[]
        for q,col,g,resident in entries:
            if resident>=0: outputs[q,col]=resident; continue
            if g<0: continue
            if g in mapping: slot=mapping[g]; hits+=1
            else:
                slot=evict[len(loaded)]; mapping[g]=slot; loaded.append(slot); misses+=1
                new_dgi[row,slot]=g
                p=slot//hot_cache.shape[1]
                if p>=hot_block_table.shape[1]: raise ValueError('hot table too short')
                plans.append((g,int(hot_block_table[req,p])*hot_cache.shape[1]+slot%hot_cache.shape[1]))
            p=slot//hot_cache.shape[1]
            if p>=hot_block_table.shape[1]: raise ValueError('hot table too short')
            outputs[q,col]=int(hot_block_table[req,p])*hot_cache.shape[1]+slot%hot_cache.shape[1]
        if union: new_lru[row]=torch.tensor(evict[len(loaded):]+loaded+hit_slots,dtype=new_lru.dtype)
        for i,(g,d) in enumerate(plans):
            q=start+i//k; col=i%k; sh[q,col]=g; sd[q,col]=d; sc[q]+=1
    hot_indices.copy_(outputs); device_global_indices.copy_(new_dgi); lru_slots.copy_(new_lru)
    if attention_indices is not None:
        attention_indices.copy_(torch.where(outputs>=0, outputs//hot_cache.shape[1]*attention_block_stride+outputs%hot_cache.shape[1],-1))
    if valid_counts is not None: valid_counts.copy_(counts)
    if compact[0] is not None:
        compact[0].copy_(sh); compact[1].copy_(sd); compact[2][:n].copy_(sc)
    if stats is not None:
        stats[0]=int(stats[0])+hits; stats[1]=int(stats[1])+misses
