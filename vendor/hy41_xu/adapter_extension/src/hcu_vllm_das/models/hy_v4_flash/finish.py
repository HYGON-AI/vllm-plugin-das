"""Pick the best 511 of 512 native candidates, compact and expand the causal suffix."""
import torch,triton
import triton.language as tl
from functools import lru_cache
@triton.jit
def _finish(X,Ids,Len,Pos,Live,Y,N:tl.constexpr):
    r=tl.program_id(0)
    lanes=tl.arange(0,512)
    id=tl.load(Ids+512*r+lanes)
    end=tl.load(Len+r)
    pos=tl.load(Pos+r).to(tl.int32)
    live=tl.load(Live+r) & (pos>=0)
    prefix=(id>=0)&(id<N)&(id<end)
    x=tl.load(X+r*N+id,mask=prefix,other=-float("inf"))
    # Input keys are already mapped into the native total order.
    bits=x.to(tl.uint32,bitcast=True)
    rank=tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000).to(tl.uint32)
    valid=prefix&(x!=-float("inf"))
    # If all slots are valid, discard one minimum score. At equal score the
    # largest index loses. If any slot is empty do not discard a valid slot.
    low=tl.min(tl.where(valid,rank,0).to(tl.int64),0)
    worst=tl.max(tl.where(valid&(rank==low),id,-1),0)
    last=tl.max(tl.where(valid&(rank==low)&(id==worst),lanes,-1),0)
    keep=valid&(lanes!=last)&(id<pos//4)
    ordered=tl.sort(tl.where(keep,id,2147483647))
    count=tl.sum(keep.to(tl.int32),0)
    extra=tl.arange(0,4)
    place=tl.where(lanes<count,ordered,pos//4)
    token=place[:,None]*4+extra[None,:]
    ok=live&(lanes[:,None]<=count)&(token<=pos)
    tl.store(Y+r*2048+lanes[:,None]*4+extra[None,:],tl.where(ok,token,-1))
@lru_cache(None)
def load():
    from lightop.fuse_topk_transform import topk_transform_ragged_v2
    return topk_transform_ragged_v2
def choose(scores,lengths,logical,live,out):
    m,n=scores.shape
    assert scores.dtype==torch.float32 and scores.is_contiguous() and n%4==0
    assert all(t.shape==(m,) and t.is_contiguous() and t.device==scores.device for t in (lengths,logical,live))
    assert out.device==scores.device and out.dtype==torch.int32 and out.shape==(m,2048) and out.is_contiguous()
    assert live.dtype==torch.bool and lengths.dtype==torch.int32 and logical.dtype in (torch.int32,torch.int64)
    lens=lengths.clamp(min=0,max=n)
    offsets=torch.zeros_like(lens)
    ids=torch.empty((m,512),device=scores.device,dtype=torch.int32)
    load()(scores,lens,out_offsets=offsets,out_indices=ids)
    _finish[(m,)](scores,ids,lens,logical,live,out,n,num_warps=4)
    return out

