# SPDX-License-Identifier: Apache-2.0
"""HY4-Flash PCP: compact four-token IndexPool groups before expanding."""
import torch
import triton
import triton.language as tl

@triton.jit
def _compact4(G,P,A,O,GS:tl.constexpr,PS:tl.constexpr,AS:tl.constexpr,OS:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    p=tl.load(P+row*PS).to(tl.int32)
    live=tl.load(A+row*AS)&(p>=0)
    origin=(p//4)*4
    g=tl.load(G+row*GS+col,col<511,other=-1)
    ok=live & (g>=0) & (g<(p//4))
    tail=(col==511) & live
    valid=ok|tail
    v=valid.to(tl.int32)
    n=tl.sum(v,0)
    start=tl.where(tail,origin,4*g).to(tl.int32)
    if n==512:
        a=start
        b=tl.where(start+1<=p,start+1,-1)
        c=tl.where(start+2<=p,start+2,-1)
        d=tl.where(start+3<=p,start+3,-1)
        packed=tl.reshape(tl.join(tl.join(a,c),tl.join(b,d)),(2048,))
        tl.store(O+row*OS+tl.arange(0,2048),packed)
    else:
        prefix=tl.cumsum(v,0)
        dst=tl.where(valid,prefix-1,n+col-prefix)
        for lane in tl.static_range(4):
            token=start+lane
            tl.store(O+row*OS+4*dst+lane,tl.where(valid & (token<=p),token,-1))


def expand_into(groups,positions,active,out,warps=2):
    n=groups.shape[0]
    assert groups.shape==(n,511) and groups.stride(1)==1 and groups.dtype in (torch.int32,torch.int64)
    assert active.shape==positions.shape==(n,) and active.dtype==torch.bool and positions.dtype in (torch.int32,torch.int64)
    assert out.shape==(n,2048) and out.dtype==torch.int32 and out.stride(1)==1 and out.stride(0)>=2048
    assert out.is_cuda and positions.device==active.device==groups.device==out.device
    if n:
        _compact4[(n,)](groups,positions,active,out,groups.stride(0),positions.stride(0),active.stride(0),out.stride(0),num_warps=warps)
    return out
