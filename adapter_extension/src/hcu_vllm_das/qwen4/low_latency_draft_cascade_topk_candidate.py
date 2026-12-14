# SPDX-License-Identifier: Apache-2.0
"""Partial-topk and equal-payload tiles for the offline proposal-only cascade.

An approximate partial-feature screen chooses candidates within every vocabulary
block, followed by the original full-dimensional INT8 arithmetic on selected
rows. Excluded proposal logits are -inf. No serving registration.
"""
import torch
import triton
import triton.language as tl
from .low_latency_int8_packed import _dot4


@triton.jit
def partial_screen(Q, QS, W, WS, SCORE, Y, N: tl.constexpr,
                   PK: tl.constexpr, BN: tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,PK//4)
    w=tl.load(W+n[:,None]*512+k[None,:],n[:,None]<N,0)
    q=tl.load(Q+k)
    acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
    sx=tl.load(QS);sw=tl.load(WS+n,n<N,0)
    tl.store(SCORE+n,(acc*sx)*sw,n<N)
    tl.store(Y+n,-float('inf'),n<N)


@triton.jit
def select_per_block(SCORE, IDS, N: tl.constexpr, KEEP: tl.constexpr):
    block=tl.program_id(0)
    i=tl.arange(0,512);idx=block*512+i
    score=tl.load(SCORE+idx,idx<N,-float('inf'))
    bits=score.to(tl.int32,bitcast=True)
    ordered=tl.where(bits<0,~bits,bits^(-2147483648)).to(tl.uint32)
    key=(ordered.to(tl.uint64)<<32)|(0xffffffff-idx.to(tl.uint32)).to(tl.uint64)
    sorted_key=tl.topk(key,KEEP,descending=True)
    token=(0xffffffff-sorted_key.to(tl.uint32)).to(tl.int32)
    out_i=tl.arange(0,KEEP)
    tl.store(IDS+block*KEEP+out_i,token)


@triton.jit
def refine_selected(Q,QS,W,WS,IDS,Y,T:tl.constexpr,BN:tl.constexpr):
    i=tl.program_id(0)*BN+tl.arange(0,BN)
    n=tl.load(IDS+i,i<T,0)
    k=tl.arange(0,512)
    w=tl.load(W+n[:,None]*512+k[None,:],i[:,None]<T,0)
    q=tl.load(Q+k)
    acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
    sx=tl.load(QS);sw=tl.load(WS+n,i<T,0)
    tl.store(Y+n,(acc*sx)*sw,i<T)


def project(x,weight,scales,*,partial=512,keep=32,diagnostics=False):
    from vllm import _custom_ops as ops
    assert x.shape==(1,2048) and weight.shape==(2048,248320)
    assert scales.shape==(248320,1) and partial in (512,1024,2048)
    assert keep in (32,64,512)
    q,qs,zp=ops.scaled_int8_quant(x.contiguous(),None,None,symmetric=True)
    assert zp is None
    n=248320;t=(n//512)*keep
    score=torch.empty((n,),device=x.device,dtype=torch.float32)
    ids=torch.empty((t,),device=x.device,dtype=torch.int32)
    y=torch.empty((1,n),device=x.device,dtype=x.dtype)
    screen_bn=8192//partial
    partial_screen[(triton.cdiv(n,screen_bn),)](
        q.view(torch.int32),qs,weight.t().view(torch.int32),scales,score,y,n,partial,screen_bn,
        num_warps=2,enable_fp_fusion=False)
    select_per_block[(n//512,)](score,ids,n,keep,num_warps=4)
    refine_selected[(triton.cdiv(t,4),)](
        q.view(torch.int32),qs,weight.t().view(torch.int32),scales,ids,y,t,4,
        num_warps=2,enable_fp_fusion=False)
    return (y,ids,score) if diagnostics else y
