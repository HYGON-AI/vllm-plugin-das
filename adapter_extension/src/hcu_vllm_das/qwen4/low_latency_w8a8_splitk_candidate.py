# SPDX-License-Identifier: Apache-2.0
"""Standalone small-M INT8 MFMA/split-K candidate; not enabled in serving."""
import torch
import triton
import triton.language as tl


@triton.jit
def qkv_int8_splitk(Q,W,QS,WS,P,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
                   BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    mi=tl.arange(0,16)
    ni=tl.program_id(0)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    split=tl.program_id(1)
    acc=tl.zeros((16,BN),tl.int32)
    for base in range(0,tl.cdiv(K,SPLIT*BK)):
        kk=split*tl.cdiv(K,SPLIT*BK)*BK+base*BK+ki
        q=tl.load(Q+mi[:,None]*K+kk[None,:],(mi[:,None]<M)&(kk[None,:]<K),0)
        w=tl.load(W+ni[None,:]*K+kk[:,None],(ni[None,:]<N)&(kk[:,None]<K),0)
        acc+=tl.dot(q,w)
    if SPLIT==1:
        qs=tl.load(QS+mi,mi<M,0)
        ws=tl.load(WS+ni,ni<N,0)
        out=(acc.to(tl.float32)*qs[:,None])*ws[None,:]
        tl.store(Y+mi[:,None]*N+ni[None,:],out,(mi[:,None]<M)&(ni[None,:]<N))
    else:
        tl.store(P+(split*M+mi[:,None])*N+ni[None,:],acc,(mi[:,None]<M)&(ni[None,:]<N))


@triton.jit
def qkv_finish(P,QS,WS,Y,M:tl.constexpr,N:tl.constexpr,SPLIT:tl.constexpr,B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    valid=idx<M*N
    total=tl.full((B,),0,tl.int32)
    for split in tl.static_range(SPLIT):total+=tl.load(P+split*M*N+idx,valid,0)
    qs=tl.load(QS+idx//N,valid,0);ws=tl.load(WS+idx%N,valid,0)
    tl.store(Y+idx,(total.to(tl.float32)*qs)*ws,valid)


def small_int8_mfma(q,w,qs,ws,*,bn=64,bk=256,split=1,warps=4,stages=1):
    m,k=q.shape;n=w.shape[1]
    if not (1<=m<=4 and k in (512,2048) and q.dtype==w.dtype==torch.int8
            and q.is_contiguous() and w.stride()==(1,k)
            and qs.dtype==ws.dtype==torch.float32 and qs.is_contiguous() and ws.is_contiguous()
            and qs.numel()==m and ws.numel()==n
            and q.device==w.device==qs.device==ws.device):raise ValueError('Unsupported INT8 MFMA input')
    out=torch.empty((m,n),device=q.device,dtype=torch.bfloat16)
    partial=torch.empty((split,m,n),device=q.device,dtype=torch.int32) if split>1 else out
    qkv_int8_splitk[(triton.cdiv(n,bn),split)](q,w,qs,ws,partial,out,m,n,k,bn,bk,split,num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    if split>1:qkv_finish[(triton.cdiv(m*n,256),)](partial,qs,ws,out,m,n,split,256,num_warps=4,enable_fp_fusion=False)
    return out
