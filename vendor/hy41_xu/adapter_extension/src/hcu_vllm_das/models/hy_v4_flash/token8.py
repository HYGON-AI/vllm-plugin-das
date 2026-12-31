# SPDX-License-Identifier: MIT
"""HY4.1 token FP8 fusion for gfx938, private DP8 adapter."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _tokenize(x, Y, S, r, j, N: tl.constexpr):
    a = x.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 0) * (1. / 448.), 1. / (448. * 512.))
    q = a * tl.div_rn(1., scale)
    tl.store(Y+r*N+j, tl.minimum(448., tl.maximum(-448., q)).to(tl.float8e4nv))
    tl.store(S+r, scale)

@triton.jit
def _gate_quant(X, Gate, Y, S, N: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0,N)
    g = tl.load(Gate+r*N+j).to(tl.float32)
    x = tl.load(X+r*N+j).to(tl.float32)
    p = tl.div_rn(1., 1.+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    y = (p*x).to(tl.bfloat16)
    _tokenize(y,Y,S,r,j,N)

@triton.jit
def _q_quant(X, W, Norm, Y, S, XS, EPS):
    r = tl.program_id(0)
    j = tl.arange(0,1024)
    x = tl.load(X+r*XS+j).to(tl.float32)
    w = tl.load(W+j).to(tl.float32)
    m = tl.sum(x*x,0)*(1./1024.)
    a = (x*tl.rsqrt(m+EPS)).to(tl.bfloat16)
    y = (a.to(tl.float32)*w).to(tl.bfloat16)
    tl.store(Norm+r*1024+j,y)
    _tokenize(y,Y,S,r,j,1024)

def outputs(x):
    return (torch.empty(x.shape,device=x.device,dtype=torch.float8_e4m3fn),
            torch.empty((x.shape[0],1),device=x.device,dtype=torch.float32))

def gateq(x,g,warps):
    assert x.is_cuda and x.ndim==2 and x.shape==g.shape and x.shape[1] in (4096,8192,16384)
    assert x.is_contiguous() and g.is_contiguous() and x.device==g.device and x.dtype==g.dtype==torch.bfloat16
    y,s=outputs(x)
    if x.shape[0]:
        _gate_quant[(x.shape[0],)](x,g,y,s,x.shape[-1],num_warps=warps,enable_fp_fusion=False)
    return y,s

def normq(x,w,eps):
    assert x.is_cuda and x.ndim==2 and x.shape[1]==1024 and x.stride(-1)==1
    assert w.is_contiguous() and w.shape==(1024,) and x.device==w.device and x.dtype==w.dtype==torch.bfloat16
    z=torch.empty(x.shape,device=x.device,dtype=x.dtype)
    y,s=outputs(x)
    if x.shape[0]:
        _q_quant[(x.shape[0],)](x,w,z,y,s,x.stride(0),eps,num_warps=4,enable_fp_fusion=False)
    return z,y,s

