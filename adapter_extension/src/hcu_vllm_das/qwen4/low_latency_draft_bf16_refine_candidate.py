# SPDX-License-Identifier: Apache-2.0
"""Learned private-MTP proposal: INT8 screening, local-top4 BF16 refinement.

One learned winner is emitted; remaining proposal logits are -inf. This changes
the proposal distribution. It is not a certified full-vocabulary BF16 argmax.
There are no periodic tokens or target-head changes.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def local_bf16_refine(X,W,SHORT,VALUES,IDS,BLOCK:tl.constexpr):
    tile=tl.program_id(0)
    n=tile*BLOCK+tl.arange(0,BLOCK)
    score=tl.load(SHORT+n).to(tl.float32)
    bits=score.to(tl.uint32,bitcast=True)
    bits=tl.where(score==0.,0,bits).to(tl.uint32)
    ordered=tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000).to(tl.uint32)
    key=(ordered.to(tl.uint64)<<32)|(0xffffffff-n.to(tl.uint32)).to(tl.uint64)
    selected=tl.topk(key,4,descending=True)
    ids=(0xffffffff-(selected&0xffffffff).to(tl.uint32)).to(tl.int32)
    k=tl.arange(0,2048)
    x=tl.load(X+k).to(tl.float32)
    w=tl.load(W+ids[:,None].to(tl.int64)*2048+k[None,:]).to(tl.float32)
    # Preserve the same BF16 store boundary as the original full M1 GEMV.
    value=tl.sum(w*x[None,:],1).to(tl.bfloat16).to(tl.float32)
    best=tl.max(value,0)
    winner=tl.min(tl.where(value==best,ids,2147483647),0)
    tl.store(VALUES+tile,best);tl.store(IDS+tile,winner)


@triton.jit
def expand_refined_winner(VALUES,IDS,Y,TILES:tl.constexpr,B:tl.constexpr):
    j=tl.arange(0,TILES)
    v=tl.load(VALUES+j).to(tl.float32);ids=tl.load(IDS+j)
    maximum=tl.max(v,0)
    winner=tl.min(tl.where(v==maximum,ids,2147483647),0)
    i=tl.program_id(0)*B+tl.arange(0,B)
    tl.store(Y+i,tl.where(i==winner,maximum,-float('inf')),i<248320)


def project(x,weight,q8,s8,*,block=1024,diagnostics=False):
    from .low_latency_int8_head_candidate import project as int8_project
    if not (x.shape==(1,2048) and x.dtype==torch.bfloat16 and x.is_cuda
            and x.stride(1)==1 and weight.shape==(248320,2048)
            and weight.dtype==torch.bfloat16 and weight.is_contiguous()
            and q8.shape==(2048,248320) and s8.shape==(248320,1)
            and x.device==weight.device==q8.device==s8.device and block in (512,1024)):
        raise ValueError('Unsupported private BF16 refinement profile')
    short=int8_project(x,q8[:,:131072],s8[:131072],kind='packed',bn=4,warps=2)
    tiles=131072//block
    values=x.new_empty((tiles,));ids=torch.empty((tiles,),device=x.device,dtype=torch.int32)
    local_bf16_refine[(tiles,)](x,weight,short,values,ids,block,num_warps=4)
    y=x.new_empty((1,248320))
    expand_refined_winner[(triton.cdiv(248320,1024),)](values,ids,y,tiles,1024,num_warps=4)
    return (y,values,ids,short) if diagnostics else y
