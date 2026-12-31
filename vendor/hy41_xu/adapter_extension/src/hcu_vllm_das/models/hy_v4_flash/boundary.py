# SPDX-License-Identifier: Apache-2.0
"""HY4.1 BF16 attention-to-MLP iHC boundary. Keep original gate order."""
import torch
_d8_seen=set()
def _hit(k):
    if k not in _d8_seen:
        _d8_seen.add(k)
        print('D8_FUSE',k,flush=True)

import triton
import triton.language as tl
from vllm.models.hy_v4.amd import triton_ihc as core

@triton.jit
def _post_partial(Y, R, P, W, U, Temp):
    row=tl.program_id(0)
    tile=tl.program_id(1)
    ix=tl.arange(0,2048)+tile*2048
    h=tl.arange(0,4)
    chan=ix//3072
    r=tl.load(R+row*12288+ix).to(tl.float32)
    x=tl.load(Y+row*3072+ix%3072).to(tl.float32)
    g=tl.load(P+row*4+chan)
    u=(x*g+r).to(tl.bfloat16)
    tl.store(U+row*12288+ix,u)
    z=u.to(tl.float32)
    wi=W+h[:,None]*12288+ix[None,:]
    w0=tl.load(wi)
    w1=tl.load(wi+4*12288)
    base=Temp+(row*6+tile)*9
    tl.store(base,tl.sum(z*z,axis=0))
    tl.store(base+1+h,tl.sum(w0*z[None,:],axis=1))
    tl.store(base+5+h,tl.sum(w1*z[None,:],axis=1))

@triton.jit
def _reduce_norm(U,T,A,B,W,O,G, MAG:tl.constexpr, EPS:tl.constexpr,
                 HCEPS:tl.constexpr, NORM_EPS):
    row=tl.program_id(0)
    h=tl.arange(0,4)
    ss=tl.zeros((),dtype=tl.float32)
    pre=tl.zeros((4,),dtype=tl.float32)
    post=tl.zeros((4,),dtype=tl.float32)
    for i in tl.static_range(6):
        p=T+row*54+i*9
        ss+=tl.load(p)
        pre+=tl.load(p+1+h)
        post+=tl.load(p+5+h)
    inv=tl.rsqrt(ss/12288.+EPS)
    coef=tl.sigmoid(pre*inv*tl.load(A)+tl.load(B+h))+HCEPS
    pg=MAG*tl.sigmoid(post*inv*tl.load(A+1)+tl.load(B+4+h))+HCEPS
    tl.store(G+row*4+h,pg)
    j=tl.arange(0,4096)
    val=tl.zeros((4096,),dtype=tl.float32)
    for i in tl.static_range(4):
        gate=tl.sum(tl.where(h==i,coef,0.),0)
        val+=gate*tl.load(U+row*12288+i*3072+j,j<3072,0.).to(tl.float32)
    z=val.to(tl.bfloat16).to(tl.float32)
    rr=tl.rsqrt(tl.sum(z*z,0)*(1./3072.)+NORM_EPS)
    normed=(z*rr).to(tl.bfloat16).to(tl.float32)
    tl.store(O+row*3072+j,normed*tl.load(W+j,j<3072,0.).to(tl.float32),j<3072)

@torch.library.custom_op("hy41_dp8::hc_bridge",mutates_args=(),device_types="cuda")
def bridge(y:torch.Tensor,r:torch.Tensor,p:torch.Tensor,w:torch.Tensor,
           scales:torch.Tensor,base:torch.Tensor,weight:torch.Tensor,
           mag:float,hc_eps:float,eps:float,norm_eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    _hit("ihc_bridge")
    n=y.shape[0]
    assert y.shape==(n,3072) and r.shape==(n,4,3072) and p.shape==(n,4)
    assert w.shape==(8,12288) and scales.shape==(2,) and base.shape==(8,) and weight.shape==(3072,)
    assert all(x.is_contiguous() and x.device==y.device for x in (y,r,p,w,scales,base,weight))
    assert y.dtype==r.dtype==weight.dtype==torch.bfloat16
    assert w.dtype==scales.dtype==base.dtype==p.dtype==torch.float32
    reduced,gates,u=_buffers(y,r,p)
    if n:
        tmp=p.new_empty((n,6,9))
        _post_partial[(n,6)](y,r,p,w,u,tmp,num_warps=4,enable_fp_fusion=False)
        _reduce_norm[(n,)](u,tmp,scales,base,weight,reduced,gates,mag,eps,hc_eps,norm_eps,
                           num_warps=4,enable_fp_fusion=False)
    return reduced,gates,u

def _buffers(y,r,p):
    return torch.empty_like(y),torch.empty_like(p),torch.empty_like(r)

@bridge.register_fake
def _(y,r,p,*args):
    return _buffers(y,r,p)

