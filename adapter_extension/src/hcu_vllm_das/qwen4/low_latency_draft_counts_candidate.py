# SPDX-License-Identifier: Apache-2.0
"""One-kernel drafted/verified counters; preserves native integer semantics."""
import torch
import triton
import triton.language as tl

@triton.jit
def draft_verified_counts(DRAFT,IDX,CU,DRAFTED,VERIFIED,
                         CAP:tl.constexpr,STEPS:tl.constexpr,SD0:tl.constexpr,SD1:tl.constexpr,
                         SI:tl.constexpr,SC:tl.constexpr,BONUS:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);slot=tl.load(IDX+row*SI)
    # Native torch indexing wraps valid negative state-slot indices.
    slot=tl.where(slot<0,slot+CAP,slot)
    k=tl.arange(0,BLOCK)
    token=tl.load(DRAFT+slot*SD0+k*SD1,k<STEPS,-1)
    drafted=tl.sum((token!=-1).to(tl.int32),0).to(tl.int64)
    start=tl.load(CU+row*SC);end=tl.load(CU+(row+1)*SC)
    in_forward=(end-start-BONUS).to(tl.int64)
    tl.store(DRAFTED+row,drafted);tl.store(VERIFIED+row,tl.minimum(in_forward,drafted))

def counts(draft,idx,cu,bonus=1,*,resources=None):
    assert draft.ndim==2 and 1<=draft.shape[1]<=128 and idx.ndim==cu.ndim==1
    assert cu.numel()==idx.numel()+1
    assert draft.dtype in (torch.int32,torch.int64) and idx.dtype in (torch.int32,torch.int64) and cu.dtype in (torch.int32,torch.int64)
    assert draft.device==idx.device==cu.device and draft.is_cuda
    assert isinstance(bonus,int) and 0<=bonus<=128
    result=torch.empty((2,idx.numel()),device=draft.device,dtype=torch.int64)
    if idx.numel():
        kernel=draft_verified_counts[(idx.numel(),)](draft,idx,cu,result[0],result[1],draft.shape[0],draft.shape[1],*draft.stride(),idx.stride(0),cu.stride(0),bonus,triton.next_power_of_2(draft.shape[1]),num_warps=1)
        if resources is not None:resources.update(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    return result[0],result[1]
