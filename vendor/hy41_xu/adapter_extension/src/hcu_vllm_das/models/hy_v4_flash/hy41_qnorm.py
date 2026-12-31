# SPDX-License-Identifier: MIT
"""Single read of Q latent, two distinct BF16 outputs for indexer and Q projection."""
import torch
import triton
import triton.language as tl

@triton.jit
def _hy41_qnorm(X,W,Y,Q,XS,EPS):
    r=tl.program_id(0)
    j=tl.arange(0,1024)
    a=tl.load(X+r*XS+j).to(tl.float32)
    w=tl.load(W+j).to(tl.float32)
    # Match core_b RMSNorm's reduction order and both rounding points.
    mean=tl.sum(a*a,0)*(1./1024.)
    t=(a*tl.rsqrt(mean+EPS)).to(tl.bfloat16)
    y=(t.to(tl.float32)*w).to(tl.bfloat16)
    tl.store(Y+r*1024+j,y)
    v=tl.reshape(y.to(tl.float32),(8,128))
    s=tl.maximum(tl.max(tl.abs(v),axis=1),1.e-12)*(1./448.)
    u=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(v,s[:,None]))).to(tl.float8e4nv)
    tl.store(Q+r*1024+j,tl.reshape(u.to(tl.float32)*s[:,None],(1024,)))

def hy41_qnorm(x,w,eps):
    if not (x.is_cuda and x.ndim==2 and x.shape[-1]==1024 and x.stride(1)==1
            and x.device==w.device and x.dtype==w.dtype==torch.bfloat16
            and w.shape==(1024,) and w.is_contiguous()):
        raise ValueError('Expected BF16 Q latent with width 1024')
    y=torch.empty_like(x,memory_format=torch.contiguous_format)
    q=torch.empty_like(y)
    if x.shape[0]:
        _hy41_qnorm[(x.shape[0],)](x,w,y,q,x.stride(0),eps,num_warps=4,enable_fp_fusion=False)
    return y,q
