# SPDX-License-Identifier: Apache-2.0
"""Stream disjoint compressed-KV expansions through one 256-wide online softmax."""
import torch
import triton
import triton.language as tl


@triton.jit
def _columns(Mask, Index, Counts, M, T, BM:tl.constexpr, B:tl.constexpr):
    # Sorted union of the visible columns in one query block, reused by all
    # 64 heads. The valid matrix is still consulted for each individual row.
    block=tl.program_id(0)
    r=block*BM+tl.arange(0,BM)
    count=tl.full((),0,tl.int32)
    for base in range(0,T,B):
        c=base+tl.arange(0,B)
        mask=tl.load(Mask+r[:,None]*T+c[None,:],(r[:,None]<M)&(c[None,:]<T),0)
        keep=tl.max(mask.to(tl.int32),0)
        dst=count+tl.cumsum(keep,0)-1
        tl.store(Index+block*T+dst,c,keep!=0)
        count+=tl.sum(keep,0)
    tl.store(Counts+block,count)


@triton.jit
def _update(Q,KV,Mask,Index,Counts,Acc,Stats,M,T,INITIAL:tl.constexpr,
            SPARSE:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr):
    h=tl.program_id(0)
    r=tl.program_id(1)*BM+tl.arange(0,BM)
    d=tl.arange(0,256)
    od=(r[:,None]*64+h)*256+d[None,:]
    q=tl.load(Q+od,r[:,None]<M,0.)
    ptr=Stats+(r*64+h)*2
    if INITIAL:
        acc=tl.full((BM,256),0.,tl.float32)
        maximum=tl.full((BM,),-float('inf'),tl.float32)
        denom=tl.full((BM,),0.,tl.float32)
    else:
        maximum=tl.load(ptr,r<M,-float('inf'))
        denom=tl.load(ptr+1,r<M,0.)
        acc=tl.load(Acc+od,r[:,None]<M,0.)
    block=tl.program_id(1)
    if SPARSE:
        count=tl.load(Counts+block)
    else:
        count=T
    for j in range(0,tl.cdiv(count,BN)):
        c=j*BN+tl.arange(0,BN)
        if SPARSE:
            c=tl.load(Index+block*T+c,c<count,T)
        valid=tl.load(Mask+r[:,None]*T+c[None,:],(r[:,None]<M)&(c[None,:]<T),0).to(tl.int1)
        if tl.max(tl.max(valid.to(tl.int32),1),0)>0:
            off=(c[:,None]*128+h)*256+d[None,:]
            k=tl.load(KV+off,c[:,None]<T,0.)
            logits=tl.dot(q,tl.trans(k))*(1./16.)
            logits=tl.where(valid,logits,-float("inf"))
            new_max=tl.maximum(maximum,tl.max(logits,1))
            safe=tl.where(new_max==-float('inf'),0.,new_max)
            alpha=tl.exp(maximum-safe)
            p=tl.exp(logits-safe[:,None])
            denom=denom*alpha+tl.sum(p,1)
            v=tl.load(KV+off+16384,c[:,None]<T,0.)
            acc=tl.dot(p,v.to(tl.float32),input_precision="ieee",acc=acc*alpha[:,None])
            maximum=new_max
    tl.store(ptr,maximum,r<M)
    tl.store(ptr+1,denom,r<M)
    tl.store(Acc+od,acc,r[:,None]<M)


class StreamAttention:
    def __init__(self,q):
        if q.shape[1:]!=(64,256) or q.dtype!=torch.bfloat16:
            raise ValueError("expected GLM BF16 queries")
        self.q=q.contiguous()
        self.acc=torch.empty_like(self.q,dtype=torch.float32)
        self.stats=self.acc.new_empty((len(q),64,2))
        self.initial=True

    def update(self,kv,mask,*,sparse=True):
        if (kv.shape[1:]!=(2,64,256) or mask.shape!=(len(self.q),len(kv))
                or mask.dtype!=torch.bool or kv.dtype!=self.q.dtype or not kv.is_contiguous()):
            raise ValueError("bad GLM attention tile")
        mask=mask.contiguous()
        groups=triton.cdiv(len(self.q),16)
        index=counts=None
        if sparse:
            index=mask.new_empty((groups,len(kv)),dtype=torch.int32)
            counts=mask.new_empty((groups,),dtype=torch.int32)
            _columns[(groups,)](mask,index,counts,len(self.q),len(kv),16,128,num_warps=4)
        _update[(64,groups)](self.q,kv,mask,index,counts,self.acc,self.stats,
             len(self.q),len(kv),self.initial,sparse,16,32,num_warps=4,num_stages=1)
        self.initial=False

    def finish(self):
        if self.initial:raise RuntimeError("empty attention history")
        den=self.stats[...,1:]
        torch._assert_async((den>0).all(),"no causal key for GLM54 attention")
        return self.acc.div_(den).bfloat16().flatten(1)


def tile_mask(pos,start,length,index=None,sliding=False):
    delta=pos[:,None]-torch.arange(start,start+length,device=pos.device)[None,:]
    valid=delta>=0
    if sliding:
        return valid & (delta<128)
    if index is None:return valid
    local=index-start
    # The extra column is a sink for paths belonging to another tile.
    owned=torch.zeros((len(pos),length+1),device=pos.device,dtype=torch.bool)
    owned.scatter_(1,torch.where((local>=0)&(local<length),local,length),True)
    return valid & owned[:,:length]
