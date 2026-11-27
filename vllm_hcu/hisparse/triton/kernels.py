# SPDX-License-Identifier: Apache-2.0
"""[D] UNTESTED ON DEVICE. Triton implementations and explicit CPU fallbacks.

The serial request-union resolver prioritizes deterministic reference semantics.
It is not a tuned replacement for upstream's CUDA warp/hash implementation.
Device gather stages only selected CPU host rows when no device alias exists;
that synchronous fallback is correct by construction but unmeasured on hardware.
No device discovery, stream creation or kernel launch occurs at import.
"""
from functools import wraps
from inspect import signature

import torch
from . import reference

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _gather(H, D, S, T, M, C, HOST:tl.constexpr, HOT:tl.constexpr,
                WIDTH:tl.constexpr, BS:tl.constexpr, STRIDE:tl.constexpr,
                K:tl.constexpr, COMPACT:tl.constexpr, BLOCK:tl.constexpr):
        p=tl.program_id(0)
        row=p//K; col=p%K
        enabled=col<tl.maximum(0,tl.minimum(K,tl.load(C+row))) if COMPACT else tl.load(M+p)!=0
        source=tl.load(S+p); dest=tl.load(T+p)
        if enabled and source>=0 and dest>=0 and dest<HOT:
            i=tl.arange(0,BLOCK)
            values=tl.load(H+source*WIDTH+i,mask=(i<WIDTH)&(source<HOST),other=0)
            tl.store(D+(dest//BS)*STRIDE+(dest%BS)*WIDTH+i,values,mask=i<WIDTH)

    @triton.jit
    def _invalidate(D, IDX, REQ, SLOT, GSTRIDE:tl.constexpr, STATES:tl.constexpr,
                    STRIDE:tl.constexpr, REQS:tl.constexpr, BLOCK:tl.constexpr):
        token=tl.program_id(0); group=tl.program_id(1)
        req=tl.load(REQ+token); written=tl.load(SLOT+token)
        state=tl.load(IDX+req,mask=(req>=0)&(req<REQS),other=-1)
        if state>=0 and state<STATES and written>=0 and written<=2147483647:
            i=tl.arange(0,BLOCK)
            ptr=D+group*GSTRIDE+state*STRIDE+i
            value=tl.load(ptr,mask=i<STRIDE,other=-1)
            tl.store(ptr,-1,mask=(i<STRIDE)&(value==written))

    @triton.jit
    def _translate(token, req, state, SRC, RES, HOST:tl.constexpr,
                   SOURCE:tl.constexpr, SR:tl.constexpr, SP:tl.constexpr, SB:tl.constexpr,
                   RESIDENT:tl.constexpr, RR:tl.constexpr, RP:tl.constexpr, RB:tl.constexpr):
        g=token; resident=tl.full((),-1,tl.int32)
        if SOURCE:
            page=token//SB
            block=tl.load(SRC+req*SP+page,mask=(token>=0)&(req>=0)&(req<SR)&(page<SP),other=0)
            g=tl.where((token>=0)&(block>0),block*SB+token%SB,-1)
            if RESIDENT:
                p=token//RB
                b=tl.load(RES+state*RP+p,mask=(token>=0)&(state>=0)&(state<RR)&(p<RP),other=0)
                resident=tl.where((token>=0)&(b>0),b*RB+token%RB,-1)
        return tl.where(g<HOST,g,-1),resident

    @triton.jit
    def _resident_only(IN, OUT, SRC, RES, ATT, VALID, SC,
                       first, end, req, state, K:tl.constexpr,
                       HOST:tl.constexpr, SOURCE:tl.constexpr,
                       SR:tl.constexpr, SP:tl.constexpr, SB:tl.constexpr,
                       RESIDENT:tl.constexpr, RR:tl.constexpr, RP:tl.constexpr, RB:tl.constexpr,
                       BS:tl.constexpr, ASTRIDE:tl.constexpr,
                       HAS_ATT:tl.constexpr, HAS_VALID:tl.constexpr, HAS_SWAPS:tl.constexpr):
        # A resident-only union does not read or update hot tags or LRU.
        # Translate the whole top-k vector in parallel before taking the
        # serial, reference-order hot-cache path for requests that need it.
        eligible=tl.full((),False,tl.int1)
        if RESIDENT:
            col=tl.arange(0,triton.next_power_of_2(K))
            eligible=tl.full((),True,tl.int1)
            for q in range(first,end):
                token=tl.load(IN+q*K+col,mask=col<K,other=-1)
                g,r=_translate(token,req,state,SRC,RES,HOST,SOURCE,SR,SP,SB,RESIDENT,RR,RP,RB)
                eligible=eligible&(tl.sum(((col<K)&(g>=0)&(r<0)).to(tl.int32),0)==0)
            if eligible:
                for q in range(first,end):
                    token=tl.load(IN+q*K+col,mask=col<K,other=-1)
                    g,r=_translate(token,req,state,SRC,RES,HOST,SOURCE,SR,SP,SB,RESIDENT,RR,RP,RB)
                    tl.store(OUT+q*K+col,r,mask=col<K)
                    if HAS_ATT:
                        att=tl.where(r>=0,r//BS*ASTRIDE+r%BS,-1)
                        tl.store(ATT+q*K+col,att,mask=col<K)
                    if HAS_VALID:
                        tl.store(VALID+q,tl.sum(((col<K)&((g>=0)|(r>=0))).to(tl.int32),0))
                    if HAS_SWAPS:
                        tl.store(SC+q,0)
        return eligible

    @triton.jit
    def _resolve(IN, OUT, DGI, LRU, IDX, REQ, HBT, SRC, RES, ATT, VALID,
                 SH, SD, SC, STATS, NV, N:tl.constexpr, K:tl.constexpr,
                 STATES:tl.constexpr, REGION:tl.constexpr, SLOTS:tl.constexpr,
                 MAX_UNION:tl.constexpr, HBR:tl.constexpr, HBP:tl.constexpr,
                 BS:tl.constexpr, ASTRIDE:tl.constexpr, HOST:tl.constexpr,
                 HAS_IDX:tl.constexpr, IDX_N:tl.constexpr, HAS_REQ:tl.constexpr,
                 SOURCE:tl.constexpr, SR:tl.constexpr, SP:tl.constexpr, SB:tl.constexpr,
                 RESIDENT:tl.constexpr, RR:tl.constexpr, RP:tl.constexpr, RB:tl.constexpr,
                 HAS_ATT:tl.constexpr, HAS_VALID:tl.constexpr, HAS_SWAPS:tl.constexpr,
                 HAS_STATS:tl.constexpr, HAS_NV:tl.constexpr, BLOCK:tl.constexpr):
        first=tl.program_id(0)
        valid_n=tl.minimum(N,tl.maximum(0,tl.load(NV))) if HAS_NV else N
        req=tl.load(REQ+first) if HAS_REQ else first
        req=tl.where(first<valid_n,req,-1)
        state=tl.load(IDX+req,mask=(req>=0)&(req<IDX_N),other=-1) if HAS_IDX else req
        if state<0 or state>=STATES or req<0 or req>=HBR:
            for col in range(K):
                tl.store(OUT+first*K+col,-1)
                if HAS_ATT: tl.store(ATT+first*K+col,-1)
            if HAS_VALID: tl.store(VALID+first,0)
            if HAS_SWAPS: tl.store(SC+first,0)
        else:
            previous=tl.load(REQ+first-1,mask=first>0,other=-1) if HAS_REQ else -1
            if first==0 or previous!=req:
                end=first+1
                if HAS_REQ:
                    same_request=tl.full((),True,tl.int1)
                    while (end<valid_n)&same_request:
                        next_req=tl.load(REQ+end)
                        same_request=next_req==req
                        end+=same_request.to(tl.int32)
                pos=tl.arange(0,BLOCK)
                order=tl.load(LRU+state*SLOTS+pos,mask=pos<SLOTS,other=0).to(tl.int32)
                tl.device_assert(tl.sum(((order<0)|(order>=SLOTS))&(pos<SLOTS),0)==0,'corrupt hot LRU')
                resident_only=_resident_only(IN,OUT,SRC,RES,ATT,VALID,SC,
                    first,end,req,state,K,HOST,SOURCE,SR,SP,SB,RESIDENT,RR,RP,RB,
                    BS,ASTRIDE,HAS_ATT,HAS_VALID,HAS_SWAPS)
                if not resident_only:
                    values=tl.load(DGI+state*REGION+order,mask=pos<SLOTS,other=-1)
                    protected=tl.full((BLOCK,),False,tl.int1)
                    # Protect all original hot hits before assigning any miss.
                    for q in range(first,end):
                        count=tl.full((),0,tl.int32)
                        for col in range(K):
                            token=tl.load(IN+q*K+col)
                            g,r=_translate(token,req,state,SRC,RES,HOST,SOURCE,SR,SP,SB,RESIDENT,RR,RP,RB)
                            count+=((g>=0)|(r>=0)).to(tl.int32)
                            protected=protected|((pos<SLOTS)&(r<0)&(g>=0)&(values==g))
                        if HAS_VALID: tl.store(VALID+q,count)
                    original_hits=protected
                    loaded=tl.full((BLOCK,),-1,tl.int32)
                    misses=tl.full((),0,tl.int32); hits=tl.full((),0,tl.int32)
                    for q in range(first,end):
                        for col in range(K):
                            token=tl.load(IN+q*K+col)
                            g,r=_translate(token,req,state,SRC,RES,HOST,SOURCE,SR,SP,SB,RESIDENT,RR,RP,RB)
                            physical=r
                            if r<0 and g>=0:
                                match=tl.min(tl.where((pos<SLOTS)&(values==g),pos,2147483647),0)
                                if match==2147483647:
                                    chosen=tl.min(tl.where((pos<SLOTS)&(~protected),pos,2147483647),0)
                                    tl.device_assert(chosen<SLOTS,'host union exceeds hot capacity')
                                    slot=tl.sum(tl.where(pos==chosen,order,0),0)
                                    block=tl.load(HBT+req*HBP+slot//BS,mask=slot//BS<HBP,other=0)
                                    tl.device_assert(block>0,'NULL hot block on residency miss')
                                    physical=block*BS+slot%BS
                                    if HAS_SWAPS:
                                        tl.store(SH+first*K+misses,g)
                                        tl.store(SD+first*K+misses,physical)
                                    values=tl.where(pos==chosen,g,values)
                                    protected=protected|(pos==chosen)
                                    loaded=tl.where(pos==chosen,misses,loaded)
                                    misses+=1
                                    tl.device_assert(misses+tl.sum(original_hits.to(tl.int32),0)<=MAX_UNION,'union bound exceeded')
                                else:
                                    slot=tl.sum(tl.where(pos==match,order,0),0)
                                    block=tl.load(HBT+req*HBP+slot//BS,mask=slot//BS<HBP,other=0)
                                    tl.device_assert(block>0,'NULL hot block on residency hit')
                                    physical=block*BS+slot%BS
                                    hits+=1
                            tl.store(OUT+q*K+col,physical)
                            if HAS_ATT:
                                att=tl.where(physical>=0,physical//BS*ASTRIDE+physical%BS,-1)
                                tl.store(ATT+q*K+col,att)
                    if HAS_SWAPS:
                        for q in range(first,end):
                            tl.store(SC+q,tl.minimum(K,tl.maximum(0,misses-(q-first)*K)))
                    if HAS_STATS:
                        tl.atomic_add(STATS,hits); tl.atomic_add(STATS+1,misses)
                    if misses+tl.sum(original_hits.to(tl.int32),0)>0:
                        remaining=(pos<SLOTS)&(~original_hits)&(loaded<0)
                        remain_count=tl.sum(remaining.to(tl.int32),0)
                        remain_rank=tl.cumsum(remaining.to(tl.int32),0)-1
                        hit_rank=tl.cumsum(original_hits.to(tl.int32),0)-1
                        rank=tl.where(remaining,remain_rank,tl.where(loaded>=0,remain_count+loaded,remain_count+misses+hit_rank))
                        tl.store(LRU+state*SLOTS+rank,order,mask=pos<SLOTS)
                        tl.store(DGI+state*REGION+order,values,mask=pos<SLOTS)


def _cpu_tree(value):
    if isinstance(value,torch.Tensor): return value.device.type=='cpu'
    if isinstance(value,(tuple,list)): return all(_cpu_tree(v) for v in value)
    return True


def _device_gather(a, compact):
    host, hot=a['host_cache'],a['hot_cache']
    source=a['miss_global_indices'] if compact else a['global_indices']
    dest=a['miss_hot_indices'] if compact else a['hot_indices']
    counts=a.get('miss_counts'); mask=a.get('miss_mask')
    # The kernel uses flat plan pointers. Accepting strided plan views would
    # silently select different rows from the torch reference.
    if any(value is not None and not value.is_contiguous()
           for value in (source, dest, counts, mask)):
        raise ValueError('Triton gather requires contiguous plan tensors')
    if host.device.type=='cpu':
        # Stage selected rows, not the full host pool. CPU indices require a
        # synchronization on device; no asynchronous performance claim is made.
        ids=source.to('cpu',dtype=torch.int64)
        staged=torch.zeros((ids.numel(),host.shape[1]),dtype=host.dtype)
        valid=(ids.flatten()>=0)&(ids.flatten()<host.shape[0])
        staged[valid]=host[ids.flatten()[valid]]
        host=staged.to(hot.device)
        use=(ids>=0).to(device=hot.device,dtype=torch.int32)
        if compact:
            use*= (torch.arange(ids.shape[1],device=hot.device)[None,:]<counts[:,None]).int()
        else: use*=mask
        source=torch.arange(ids.numel(),device=hot.device,dtype=source.dtype).view_as(source)
        mask=use; compact=False
    if not source.numel(): return
    hot=hot.view(torch.uint8); host=host.view(torch.uint8)
    width=hot.shape[-1]
    _gather[(source.numel(),)](host,hot,source,dest,mask if mask is not None else source,
        counts if counts is not None else source,host.shape[0],hot.shape[0]*hot.shape[1],
        width,hot.shape[1],hot.stride(0),source.shape[1],compact,triton.next_power_of_2(width))


def _device_resolve(a):
    idx=a['global_indices']; hot=a['hot_cache']; lru=a['lru_slots']; dgi=a['device_global_indices']
    if not idx.numel(): return
    for name,value in a.items():
        if isinstance(value,torch.Tensor) and name != 'host_cache' and value.device != hot.device:
            raise ValueError('resolver tensors must share the hot-cache device')
        if isinstance(value,torch.Tensor) and name not in ('hot_cache','host_cache') and not value.is_contiguous():
            raise ValueError('Triton resolver requires contiguous index/output tensors')
    if not 1 <= a['max_union_rows'] <= lru.shape[1] <= 32768:
        raise ValueError('invalid device hot-union geometry')
    def optional(name): return a[name] if a[name] is not None else idx
    def dim(name,i): return a[name].shape[i] if a[name] is not None else 0
    _resolve[(idx.shape[0],)](idx,a['hot_indices'],dgi,lru,optional('request_state_indices'),
        optional('request_ids'),a['hot_block_table'],optional('source_block_table'),
        optional('resident_block_table'),optional('attention_indices'),optional('valid_counts'),
        optional('swap_host_physical_rows'),optional('swap_device_physical_rows'),optional('swap_counts'),
        optional('stats'),optional('num_valid_rows'),idx.shape[0],idx.shape[1],dgi.shape[0],
        a['region_stride'],lru.shape[1],a['max_union_rows'],a['hot_block_table'].shape[0],
        a['hot_block_table'].shape[1],hot.shape[1],a['attention_block_stride'],a['host_cache'].shape[0],
        a['request_state_indices'] is not None,dim('request_state_indices',0),a['request_ids'] is not None,
        a['source_block_table'] is not None,dim('source_block_table',0),dim('source_block_table',1),a['source_block_size'],
        a['resident_block_table'] is not None,dim('resident_block_table',0),dim('resident_block_table',1),a['resident_block_size'],
        a['attention_indices'] is not None,a['valid_counts'] is not None,a['swap_counts'] is not None,
        a['stats'] is not None,a['num_valid_rows'] is not None,triton.next_power_of_2(lru.shape[1]),num_warps=1)


def _wrapper(name):
    twin=getattr(reference,name)
    @wraps(twin)
    def dispatch(*args,**kwargs):
        bound=signature(twin).bind(*args,**kwargs); bound.apply_defaults(); a=bound.arguments
        if all(_cpu_tree(v) for v in a.values()): return twin(*args,**kwargs)
        if triton is None: raise NotImplementedError('Triton unavailable; use the explicit CPU reference')
        if name.startswith('gather'): return _device_gather(a,name=='gather_compact')
        if name=='resolve_residency': return _device_resolve(a)
        d=a['device_global_indices']; req=a['req_id_per_token']
        if req.numel() and d.numel():
            _invalidate[(req.numel(),d.shape[0])](d,a['request_state_indices'],req,a['written_slots'],
                d.stride(0),a['num_state_rows'],a['region_stride'],a['request_state_indices'].numel(),
                triton.next_power_of_2(a['region_stride']))
    dispatch.__doc__='[D] UNTESTED ON DEVICE. '+(twin.__doc__ or '')+' CPU inputs use the tested reference.'
    return dispatch


resolve_residency=_wrapper('resolve_residency')
invalidate_written_slots=_wrapper('invalidate_written_slots')
gather_plan=_wrapper('gather_plan')
gather_compact=_wrapper('gather_compact')
