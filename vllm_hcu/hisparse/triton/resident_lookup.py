"""Direct lookup of scheduler-published resident pages; no hot-cache work."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

if triton is not None:
    @triton.jit
    def _resident_lookup(I, REQ, IDX, BT, NV, OUT, COUNTS,
                         N:tl.constexpr, K:tl.constexpr, NR:tl.constexpr,
                         NS:tl.constexpr, PAGES:tl.constexpr,
                         BS:tl.constexpr, STRIDE:tl.constexpr,
                         HAS_COUNTS:tl.constexpr, BK:tl.constexpr):
        row=tl.program_id(0); col=tl.program_id(1)*BK+tl.arange(0,BK)
        valid_row=row<tl.minimum(N,tl.maximum(0,tl.load(NV)))
        req=tl.load(REQ+row,mask=valid_row,other=-1)
        state=tl.load(IDX+req,mask=(req>=0)&(req<NR),other=-1)
        token=tl.load(I+row*K+col,mask=col<K,other=-1)
        page=token//BS
        block=tl.load(BT+state*PAGES+page,
            mask=(col<K)&(token>=0)&(state>=0)&(state<NS)&(page<PAGES),other=0)
        good=valid_row&(token>=0)&(block>0)
        physical=tl.where(good,block*STRIDE+token%BS,-1)
        tl.store(OUT+row*K+col,physical,mask=col<K)
        if HAS_COUNTS:
            tl.atomic_add(COUNTS+row,tl.sum(((col<K)&good).to(tl.int32),0))


def resident_lookup(indices, requests, states, block_table, num_valid_rows,
                    block_size, attention_stride, out, valid_counts=None):
    """Re-read current page mappings; never cache addresses across an update."""
    n,k=indices.shape
    if valid_counts is not None:
        valid_counts.zero_()
    if not n or not k:
        return
    if indices.device.type=='cpu':
        valid_n=max(0,min(n,int(num_valid_rows.item())))
        for row in range(n):
            req=int(requests[row]) if row<valid_n else -1
            state=int(states[req]) if 0<=req<states.numel() else -1
            for col in range(k):
                token=int(indices[row,col]); page=token//block_size
                block=int(block_table[state,page]) if token>=0 and 0<=state<block_table.shape[0] and page<block_table.shape[1] else 0
                out[row,col]=block*attention_stride+token%block_size if block>0 else -1
            if valid_counts is not None:
                valid_counts[row]=(out[row]>=0).sum()
        return
    if triton is None:
        raise NotImplementedError('resident lookup requires Triton')
    if not all(t.is_contiguous() for t in (indices,requests,states,block_table,out)):
        raise ValueError('resident lookup requires contiguous tables and rows')
    _resident_lookup[(n,triton.cdiv(k,256))](indices,requests,states,block_table,
        num_valid_rows,out,valid_counts if valid_counts is not None else out,
        n,k,states.numel(),block_table.shape[0],block_table.shape[1],
        block_size,attention_stride,valid_counts is not None,256,num_warps=4)
