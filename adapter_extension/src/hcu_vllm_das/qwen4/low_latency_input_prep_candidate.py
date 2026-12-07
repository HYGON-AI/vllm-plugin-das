# SPDX-License-Identifier: Apache-2.0
"""Unhooked input metadata expansion, positions and token assembly in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def input_prep(IDX,QSL,COMPUTED,POS,SEQ,INPUT,LAST,PREFILL,DRAFT,CU,EXP,LOCAL,LOGITS,
               MAX_REQS:tl.constexpr,DS:tl.constexpr,NEW:tl.constexpr,BLOCK:tl.constexpr):
    req=tl.program_id(0);nr=tl.num_programs(0)-1;b=tl.arange(0,BLOCK)
    if req==nr:
        for start in range(nr,MAX_REQS,BLOCK):
            i=start+b;tl.store(SEQ+i,0,i<MAX_REQS)
        return
    slot=tl.load(IDX+req);start=tl.load(QSL+req);end=tl.load(QSL+req+1)
    computed=tl.load(COMPUTED+slot);seq=computed+end-start
    tl.store(SEQ+req,seq)
    for offset in range(0,end-start,BLOCK):
        i=offset+b;tl.store(POS+start+i,computed+i,i<end-start)
    lo=tl.load(CU+req);hi=tl.load(CU+req+1);n=hi-lo;nd=n-NEW
    tl.store(EXP+lo+b,slot,b<n);tl.store(LOCAL+lo+b,b,b<n)
    tl.store(LOGITS+lo+b,end-n+b,b<n)
    prefill=tl.load(PREFILL+slot)
    if seq>prefill:
        if NEW>0 and seq-n>=prefill:
            tl.store(INPUT+end-n,tl.load(LAST+slot))
        if nd>0:
            token=tl.load(DRAFT+slot*DS+b,b<nd,0)
            tl.store(INPUT+end-nd+b,token,b<nd)


def prepare(idx,qsl,computed,pos,seq,inputs,last,prefill,draft,cu,total_logits,
            *,max_expand=3,new=1,resources=None):
    assert new in (0,1) and idx.ndim==1 and qsl.numel()==cu.numel()==idx.numel()+1
    assert draft.ndim==2 and draft.stride(1)==1
    assert idx.dtype in (torch.int32,torch.int64)
    assert qsl.dtype==cu.dtype==torch.int32 and computed.dtype in (torch.int32,torch.int64)
    assert pos.dtype==torch.int64 and seq.dtype==inputs.dtype==torch.int32
    assert all(t.device==idx.device and t.is_contiguous() for t in (idx,qsl,computed,pos,seq,inputs,last,prefill,cu))
    assert draft.device==idx.device
    assert max_expand<=draft.shape[1]+new and max_expand>=1
    expanded=idx.new_empty(total_logits)
    local=torch.empty(total_logits,device=idx.device,dtype=torch.int32)
    logits=torch.empty(total_logits,device=idx.device,dtype=torch.int64)
    kernel=input_prep[(idx.numel()+1,)](idx,qsl,computed,pos,seq,inputs,last,prefill,draft,cu,
        expanded,local,logits,seq.numel(),draft.stride(0),new,triton.next_power_of_2(max(32,max_expand)),num_warps=1)
    if resources is not None:resources.update(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    return expanded,local,logits
