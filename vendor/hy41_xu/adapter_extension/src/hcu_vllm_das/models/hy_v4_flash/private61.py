# SPDX-License-Identifier: Apache-2.0
"""Make the actual FlashMLA working set in one launch, never mutating logical top-k."""
import torch
import triton
import triton.language as tl

@triton.jit
def _private_rows(LOGICAL, REQ, BT, OUT, NREQ, NBLOCK, BT_ROWS,
                  PAGE:tl.constexpr, STRIDE:tl.constexpr, WIDTH:tl.constexpr, TILE:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*TILE+tl.arange(0,TILE)
    req=tl.load(REQ+row)
    key=tl.load(LOGICAL+row*2048+j)
    page=key//PAGE
    ok=(key>=0)&(page<NBLOCK)&(req>=0)&(req<NREQ)
    physical=tl.load(BT+req*BT_ROWS+page,mask=ok,other=0)
    # Negative logical tokens, not physical page zero, are masked in Core.
    val=tl.where(ok,physical*STRIDE+(key%PAGE),-1)
    tl.store(OUT+row*WIDTH+j,val)

def private_rows(logical, req, table, stride, width, tile=256, warps=2, block=64):
    n=logical.shape[0]
    assert logical.shape==(n,2048) and logical.is_contiguous()
    assert req.shape==(n,) and req.is_contiguous() and table.ndim==2 and table.stride(1)==1
    assert logical.device==req.device==table.device and logical.is_cuda
    assert logical.dtype==req.dtype==table.dtype==torch.int32
    assert width in (512,2048) and width%tile==0 and block in (64,128,256) and stride>=block and stride%64==0
    out=logical.new_empty((1,n,width))
    if n:
        _private_rows[(n,width//tile)](logical,req,table,out,table.shape[0],table.shape[1],
          table.stride(0),PAGE=block,STRIDE=stride,WIDTH=width,TILE=tile,num_warps=warps)
    return out

