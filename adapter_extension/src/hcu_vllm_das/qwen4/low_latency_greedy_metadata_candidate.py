# SPDX-License-Identifier: Apache-2.0
"""Offline greedy prefix selection plus per-request integer metadata; unhooked."""
import torch
import triton
import triton.language as tl
from .low_latency_greedy_rejection_candidate import greedy_local_argmax


@triton.jit
def greedy_reject_metadata_finish(VALUES,IDS,DRAFT,CU,SAMPLED,COUNT,REJECTED,
                                  IDX,SEQ,PREFILL,STATE,DRAFTED,VERIFIED,
                                  NB:tl.constexpr,PNB:tl.constexpr,OUT:tl.constexpr,
                                  STEPS:tl.constexpr,SD0:tl.constexpr,SD1:tl.constexpr,
                                  SI:tl.constexpr,SS:tl.constexpr,BLOCK:tl.constexpr,INCLUDE_METRICS:tl.constexpr):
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
    slot=tl.load(IDX+req*SI)
    seq_len=tl.load(SEQ+req*SS);prefill_len=tl.load(PREFILL+slot)
    chunked=seq_len<prefill_len
    sampled=tl.where(chunked,0,accepted)
    rejected=tl.where(chunked,0,end-start-sampled)
    tl.store(COUNT+req,sampled);tl.store(REJECTED+req,rejected)
    if INCLUDE_METRICS:
        k=tl.arange(0,BLOCK)
        token=tl.load(STATE+slot*SD0+k*SD1,k<STEPS,-1)
        drafted=tl.sum((token!=-1).to(tl.int32),0).to(tl.int64)
        in_forward=(end-start-1).to(tl.int64)
        tl.store(DRAFTED+req,drafted);tl.store(VERIFIED+req,tl.minimum(in_forward,drafted))


def sample_with_metadata(logits,draft,cu,steps,idx,seq,prefill,state,*,resources=None,include_metrics=True):
    assert logits.ndim==2 and logits.stride(1)==1
    assert logits.dtype in (torch.float32,torch.bfloat16,torch.float16)
    assert draft.dtype in (torch.int32,torch.int64) and cu.dtype in (torch.int32,torch.int64)
    assert cu.stride(0)==draft.stride(0)==1
    assert state.ndim==2 and state.shape[1]==steps and 1<=steps<=128
    assert state.dtype in (torch.int32,torch.int64)
    assert idx.dtype in (torch.int32,torch.int64) and seq.dtype in (torch.int32,torch.int64)
    assert idx.is_contiguous() and seq.is_contiguous()
    reqs=cu.numel()-1;rows,vocab=logits.shape;blocks=triton.cdiv(vocab,8192)
    assert idx.shape==seq.shape==(reqs,)
    assert all(t.device==logits.device for t in (draft,cu,idx,seq,prefill,state))
    values=torch.empty((rows,blocks),device=logits.device,dtype=torch.float32)
    ids=torch.empty((rows,blocks),device=logits.device,dtype=torch.int64)
    sampled=torch.empty((reqs,steps+1),device=logits.device,dtype=torch.int64)
    num_sampled=torch.empty((reqs,),device=logits.device,dtype=torch.int32)
    num_rejected=torch.empty_like(num_sampled)
    metrics=torch.empty((2,reqs),device=logits.device,dtype=torch.int64) if include_metrics else None
    drafted=num_sampled if metrics is None else metrics[0]
    verified=num_sampled if metrics is None else metrics[1]
    a=greedy_local_argmax[(rows,blocks)](logits,values,ids,vocab,logits.stride(0),blocks,8192,num_warps=4)
    b=greedy_reject_metadata_finish[(reqs,)](values,ids,draft,cu,sampled,num_sampled,num_rejected,
        idx,seq,prefill,state,drafted,verified,blocks,triton.next_power_of_2(blocks),steps+1,
        steps,*state.stride(),idx.stride(0),seq.stride(0),triton.next_power_of_2(steps),include_metrics,num_warps=1)
    if resources is not None:
        resources.update(local=dict(registers=a.n_regs,spills=a.n_spills,shared=a.metadata.shared),finish=dict(registers=b.n_regs,spills=b.n_spills,shared=b.metadata.shared))
    return sampled,num_sampled,num_rejected,(drafted if include_metrics else None),(verified if include_metrics else None)
