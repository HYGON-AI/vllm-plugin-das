# SPDX-License-Identifier: Apache-2.0
"""DP8 HY4.1 IndexPool: position tables scoped to one decode forward."""
import torch
_d8_seen=set()
def _hit(k):
    if k not in _d8_seen:
        _d8_seen.add(k)
        print('D8_FUSE',k,flush=True)

import triton
import triton.language as tl
from .indexpool_triton import _fwht_round

@triton.jit
def _rotate_fwht117(X,C,S,Q,Scale,InputW,OutputW,ROW:tl.constexpr,HEAD:tl.constexpr,H:tl.constexpr):
    i=tl.program_id(0)
    row=i//H
    head=i%H
    j=tl.arange(0,128)
    phase=j%32
    base=X+row*ROW+head*HEAD
    orig=tl.load(base+j,mask=j<64,other=0.).to(tl.float32)
    even=tl.load(base+64+2*phase).to(tl.float32)
    odd=tl.load(base+65+2*phase).to(tl.float32)
    c=tl.load(C+row*64+(j%64))
    s=tl.load(S+row*64+(j%64))
    a=tl.where(j<96,even,odd)
    b=tl.where(j<96,-odd,even)
    rot=(a*c+b*s).to(tl.bfloat16).to(tl.float32)
    x=tl.where(j<64,orig,rot)
    for bit in tl.static_range(7):
        x=_fwht_round(x,1<<bit)
    x=x*(128.0**-0.5)
    magnitude=tl.maximum(tl.max(tl.abs(x),0),1.e-4)
    scale=tl.exp2(tl.ceil(tl.log2(tl.div_rn(magnitude,448.))))
    scale=tl.where(tl.sum((x!=x).to(tl.int32),0)>0,float("nan"),scale)
    scaled=tl.div_rn(x,scale)
    q=tl.minimum(tl.maximum(scaled,-448.),448.)
    tl.store(Q+i*128+j,tl.where(scaled!=scaled,float("nan"),q))
    tl.store(Scale+i,scale)
    w=tl.load(InputW+i).to(tl.float32)
    v=w*(16.0**-0.5*128.0**-0.5)
    tl.store(OutputW+i,v*scale)

def weighted117(x,cs,weight):
    assert x.ndim==3 and x.shape[1]==16 and weight.dtype==torch.bfloat16 and weight.is_contiguous() and weight.shape==x.shape[:2]
    h=x.shape[1] if x.ndim==3 else 1
    n=x.shape[0]
    c,s=cs
    assert x.shape[-1]==128 and x.ndim in (2,3) and x.stride(-1)==1
    assert x.dtype==torch.bfloat16 and c.shape==s.shape==(n,64)
    assert c.is_contiguous() and s.is_contiguous() and c.device==s.device==x.device
    q=torch.empty((n*h,128),dtype=torch.float8_e4m3fn,device=x.device)
    scales=torch.empty(n*h,device=x.device,dtype=torch.float32)
    w=torch.empty((n,16),device=x.device,dtype=torch.float32)
    if n:
        _rotate_fwht117[(n*h,)](x,c,s,q,scales,weight,w,x.stride(0),x.stride(1) if h>1 else 0,h,
                            num_warps=4,enable_fp_fusion=False)
    return q,scales,w

