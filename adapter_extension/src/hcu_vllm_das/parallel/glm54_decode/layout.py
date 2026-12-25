# SPDX-License-Identifier: Apache-2.0
"""Prepack the immutable weight once. Keep the INT8 codes and FP32 scales exact."""
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _quant(Z,A,S):
    row=tl.program_id(0)
    d=tl.arange(0,512)
    x=tl.load(Z+row*576+d).to(tl.float32)
    r=tl.maximum(tl.div_rn(tl.max(tl.abs(x),0),127.),1e-12)
    y=tl.maximum(-127.,tl.minimum(127.,tl.div_rn(x,r)))
    tl.store(A+row*512+d,libdevice.rint(y).to(tl.int8))
    tl.store(S+row,r)

@triton.jit
def _mm(A,B,R,C,Z,Y,M,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
        MODE:tl.constexpr,ORDER:tl.constexpr):
    p=tl.program_id(0)
    nb=28672//BN
    if ORDER==0:
        i=p%tl.cdiv(M,BM)
        j=p//tl.cdiv(M,BM)
    elif ORDER==1:
        i=p//nb
        j=p%nb
    else:
        i=p%8
        j=p//8
    r=i*BM+tl.arange(0,BM)
    c=j*BN+tl.arange(0,BN)
    t=tl.arange(0,BK)
    a0=r[:,None]*512+t[None,:]
    acc=tl.full((BM,BN),0,tl.int32)
    for u in range(512//BK):
        a=tl.load(A+a0+u*BK)
        if MODE==0:
            b=tl.load(B+c[:,None]*512+u*BK+t[None,:])
        elif MODE==1:
            b=tl.load(B+c[:,None]*BK+u*BK*28672+t[None,:])
        else:
            b=tl.load(B+j*BN*512+u*BK*BN+tl.arange(0,BN)[:,None]*BK+t[None,:])
        acc=tl.dot(a,tl.trans(b),acc)
    row=tl.load(R+r,r<M,0.)
    col=tl.load(C+c)
    y=((acc.to(tl.float32)*row[:,None])*col[None,:]).to(tl.bfloat16)
    h=c//448
    d=c%448
    off=r[:,None]*32768+h[None,:]*256
    dst=off+tl.where(d<192,d,16384+d-192)[None,:]
    tl.store(Y+dst,y,r[:,None]<M)
    mask=(r[:,None]<M)&(d[None,:]<64)
    rope=tl.load(Z+r[:,None]*576+512+d[None,:],mask,0.)
    tl.store(Y+off+192+d[None,:],rope,mask)

def pack(w,mode,bn=128,bk=64):
    if mode==0:return w
    if mode==1:return w.view(28672,512//bk,bk).transpose(0,1).contiguous()
    return w.view(-1,bn,512//bk,bk).transpose(1,2).contiguous()

def apply(z,w,c,y,cfg):
    mode,order,bn,bk,stages=cfg
    if (len(z)<128 or z.shape[1:]!=(576,) or not z.is_contiguous() or z.dtype!=torch.bfloat16
            or y.shape!=(len(z),2,64,256) or y.dtype!=torch.bfloat16 or not y.is_contiguous()
            or w.numel()!=28672*512 or w.dtype!=torch.int8 or not w.is_contiguous()
            or c.numel()!=28672 or c.dtype!=torch.float32 or not c.is_contiguous()
            or not z.is_cuda or not (z.device==y.device==c.device==w.device)):
        raise ValueError("invalid projected KV operands")
    m=len(z)
    a=z.new_empty(((m+127)//128*128,512),dtype=torch.int8)
    r=z.new_empty((m,),dtype=torch.float32)
    _quant[(m,)](z,a,r,num_warps=2,enable_fp_fusion=False)
    size=1024 if order==2 else m
    _mm[(triton.cdiv(size,128)*(28672//bn),)](a,w,r,c,z,y,size,128,bn,bk,mode,order,
                 num_warps=4,num_stages=stages,enable_fp_fusion=False)
    if order==2:
        assert 1024<m<=1040
        _mm[(28672//bn,)](a[1024:],w,r[1024:],c,z[1024:],y[1024:],m-1024,16,bn,bk,mode,1,
                 num_warps=2,num_stages=stages,enable_fp_fusion=False)
