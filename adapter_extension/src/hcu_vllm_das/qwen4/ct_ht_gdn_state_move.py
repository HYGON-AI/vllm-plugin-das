"""Experimental GDN gather+mask and writeback, no routing or recurrence change.
Standalone qualification only. Caller must already guarantee private valid slots.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _move_slots(Pages,Ids,Has,Dense,S:tl.constexpr,I:tl.constexpr,J:tl.constexpr,READ:tl.constexpr,B:tl.constexpr):
    chunk=tl.program_id(0)
    row=tl.program_id(1)
    src=tl.load(Ids+row*I).to(tl.int64)
    offs=chunk*B+tl.arange(0,B)
    dst=row*524288+offs
    addr=src*S+offs
    if READ:
        keep=tl.load(Has+row*J).to(tl.int1)
        if keep:
            x=tl.load(Pages+addr)
        else:
            x=tl.full((B,),0.0,tl.float32)
        tl.store(Dense+dst,x)
    else:
        x=tl.load(Dense+dst)
        tl.store(Pages+addr,x)

def run(pages,ids,mask,dense,read,B,warps):
    n=ids.numel()
    assert (pages.ndim==4 and tuple(pages.shape[1:])==(32,128,128) and pages.stride()[1:]==(16384,128,1)
            and pages.stride(0)>=524288 and pages.dtype==torch.float32 and pages.device.type=='cuda'
            and dense.shape==(n,32,128,128) and dense.dtype==pages.dtype and dense.is_contiguous()
            and ids.ndim==1 and ids.dtype in (torch.int32,torch.int64) and mask.shape==(n,) and mask.dtype==torch.bool
            and mask.device==ids.device==dense.device==pages.device and 1<=n<=64 and B in (2048,4096,8192))
    _move_slots[(524288//B,n)](pages,ids,mask,dense,pages.stride(0),ids.stride(0),mask.stride(0),read,B,num_warps=warps,num_stages=1)
