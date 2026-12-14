# SPDX-License-Identifier: Apache-2.0
"""Offline exact greedy rejection for finite or -inf logits; no serving hook."""
import torch
import triton
import triton.language as tl

@triton.jit
def greedy_local_argmax(LOGITS,VALUES,IDS,V:tl.constexpr,SX:tl.constexpr,NB:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);part=tl.program_id(1)
    col=part*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(LOGITS+row*SX+col,col<V,float('-inf')).to(tl.float32)
    value,offset=tl.max(x,0,return_indices=True)
    tl.store(VALUES+row*NB+part,value)
    tl.store(IDS+row*NB+part,part*BLOCK+offset)

@triton.jit
def greedy_reject_finish(VALUES,IDS,DRAFT,CU,SAMPLED,COUNT,NB:tl.constexpr,PNB:tl.constexpr,OUT:tl.constexpr):
    req=tl.program_id(0);start=tl.load(CU+req);end=tl.load(CU+req+1)
    n=end-start-1;parts=tl.arange(0,PNB)
    accepting=True;accepted=tl.full((),0,tl.int32)
    for i in range(n+1):
        if accepting:
            maxima=tl.load(VALUES+(start+i)*NB+parts,parts<NB,float('-inf'))
            part=tl.argmax(maxima,0)
            target=tl.load(IDS+(start+i)*NB+part).to(tl.int64)
            tl.store(SAMPLED+req*OUT+i,target)
            accepted+=1
            if i<n:
                draft=tl.load(DRAFT+start+i+1).to(tl.int64)
                accepting=(draft>=0)&(draft==target)
    tl.store(COUNT+req,accepted)

def sample(logits,draft,cu,steps,*,resources=None):
    assert logits.ndim==2 and logits.stride(1)==1
    assert logits.dtype in (torch.float32,torch.bfloat16,torch.float16)
    assert draft.dtype in (torch.int32,torch.int64) and cu.dtype in (torch.int32,torch.int64)
    rows,vocab=logits.shape;blocks=triton.cdiv(vocab,8192)
    values=torch.empty((rows,blocks),device=logits.device,dtype=torch.float32)
    ids=torch.empty((rows,blocks),device=logits.device,dtype=torch.int64)
    # Native padding after COUNT is unspecified and never part of comparison.
    sampled=torch.empty((cu.numel()-1,steps+1),device=logits.device,dtype=torch.int64)
    count=torch.empty((cu.numel()-1,),device=logits.device,dtype=torch.int32)
    a=greedy_local_argmax[(rows,blocks)](logits,values,ids,vocab,logits.stride(0),blocks,8192,num_warps=4)
    b=greedy_reject_finish[(cu.numel()-1,)](values,ids,draft,cu,sampled,count,blocks,triton.next_power_of_2(blocks),steps+1,num_warps=1)
    if resources is not None:
        resources.update(local=dict(registers=a.n_regs,spills=a.n_spills,shared=a.metadata.shared),finish=dict(registers=b.n_regs,spills=b.n_spills,shared=b.metadata.shared))
    return sampled,count
