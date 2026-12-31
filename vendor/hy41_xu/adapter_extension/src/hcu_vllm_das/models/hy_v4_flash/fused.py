# SPDX-License-Identifier: Apache-2.0
"""DP8 HY4.1 paired normalization and Engram lookup normalization."""
import torch
_d8_seen=set()
def _hit(k):
    if k not in _d8_seen:
        _d8_seen.add(k)
        print('D8_FUSE',k,flush=True)

import triton
import triton.language as tl

@triton.jit
def _paired(A,B,G,H,Y,SA,SB,EPS):
    i=tl.program_id(0)
    part=tl.program_id(1)
    j=tl.arange(0,4096)
    m=j<3072
    if part==0:
        x=tl.load(A+i*SA+j,m,0.).to(tl.float32)
        w=tl.load(G+j,m,0.).to(tl.float32)
    else:
        x=tl.load(B+i*SB+j,m,0.).to(tl.float32)
        w=tl.load(H+j,m,0.).to(tl.float32)
    mean=tl.sum(x*x,0)*(1./3072.)
    norm=(x*tl.rsqrt(mean+EPS)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+i*6144+part*3072+j,norm*w,m)

@torch.library.custom_op('hy41_dp8::normcat',mutates_args=(),device_types='cuda')
def normcat(a:torch.Tensor,b:torch.Tensor,g:torch.Tensor,h:torch.Tensor,eps:float)->torch.Tensor:
    _hit("dual_norm")
    n=a.shape[0]
    assert a.shape==b.shape==(n,3072) and a.stride(1)==b.stride(1)==1
    assert g.shape==h.shape==(3072,) and g.is_contiguous() and h.is_contiguous()
    assert a.device==b.device==g.device==h.device and a.dtype==b.dtype==g.dtype==h.dtype==torch.bfloat16
    y=a.new_empty((n,6144))
    if n:
        _paired[(n,2)](a,b,g,h,y,a.stride(0),b.stride(0),eps,num_warps=4,enable_fp_fusion=False)
    return y

@normcat.register_fake
def _(a,b,g,h,eps):
    return a.new_empty((a.shape[0],6144))

@triton.jit
def _lookup_norm(R,Ids,G,Y,RS,IS):
    row=tl.program_id(0)
    head=tl.program_id(1)
    j=tl.arange(0,128)
    live=tl.load(Ids+row*IS+head)>=0
    x=tl.load(R+row*RS+head*96+j,(j<96)&live,0.).to(tl.float32)
    g=tl.load(G+head*96+j,j<96,0.).to(tl.float32)
    inv=tl.rsqrt(tl.sum(x*x,0)*(1./96.)+1.1920928955078125e-7)
    tl.store(Y+row*1536+head*96+j,x*inv*g,j<96)

@torch.library.custom_op('hy41_dp8::lookup_norm',mutates_args=(),device_types='cuda')
def lookup_norm(r:torch.Tensor,ids:torch.Tensor,g:torch.Tensor)->torch.Tensor:
    _hit("engram_norm")
    n=r.shape[0]
    assert r.shape==(n,16,96) and r.stride(1)==96 and r.stride(2)==1
    assert ids.shape==(n,16) and ids.stride(1)==1 and g.shape==(16,96) and g.is_contiguous()
    assert r.dtype==torch.bfloat16 and ids.dtype in (torch.int32,torch.int64) and g.dtype==torch.float32
    assert r.device==ids.device==g.device
    y=r.new_empty((n,1536))
    if n:
        _lookup_norm[(n,16)](r,ids,g,y,r.stride(0),ids.stride(0),num_warps=1,enable_fp_fusion=False)
    return y

@lookup_norm.register_fake
def _(r,ids,g):
    return r.new_empty((r.shape[0],1536))

