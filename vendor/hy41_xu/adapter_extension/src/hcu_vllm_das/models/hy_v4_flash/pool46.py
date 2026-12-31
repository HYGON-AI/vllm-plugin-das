"""Full precision pooling candidates for 4 keys x 128 channels."""
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
from torch.nn import functional as F
@triton.jit
def _sum4(a,b,c,d,O:tl.constexpr):
    if O==0:return ((a+b)+c)+d
    if O==1:return (a+b)+(c+d)
    return (a+c)+(b+d)

@triton.jit
def _pool(V,G,A,W,Y,P:tl.constexpr,S:tl.constexpr,DIV:tl.constexpr,NORM:tl.constexpr,
          STR:tl.constexpr,EPS:tl.constexpr):
    row=tl.program_id(0)
    c=tl.arange(0,128)
    k=row*4*STR+c
    a=tl.load(G+k)+tl.load(A+c)
    b=tl.load(G+k+STR)+tl.load(A+128+c)
    d=tl.load(G+k+2*STR)+tl.load(A+256+c)
    e=tl.load(G+k+3*STR)+tl.load(A+384+c)
    high=tl.maximum(tl.maximum(a,b),tl.maximum(d,e))
    a=libdevice.exp(a-high)
    b=libdevice.exp(b-high)
    d=libdevice.exp(d-high)
    e=libdevice.exp(e-high)
    total=_sum4(a,b,d,e,P)
    if DIV:
        q0=tl.div_rn(a,total)
        q1=tl.div_rn(b,total)
        q2=tl.div_rn(d,total)
        q3=tl.div_rn(e,total)
    else:
        inv=tl.div_rn(1.,total)
        q0=a*inv
        q1=b*inv
        q2=d*inv
        q3=e*inv
    r=_sum4(q0*tl.load(V+k),q1*tl.load(V+k+STR),q2*tl.load(V+k+STR*2),q3*tl.load(V+k+STR*3),S)
    if NORM:
        var=tl.sum(r*r,0)*(1./128.)
        z=(r*tl.rsqrt(var+EPS))*tl.load(W+c)
        tl.store(Y+row*128+c,z)
    else:
        tl.store(Y+row*128+c,r)

def run(v,g,ape,w,eps,cfg):
    assert v.shape==g.shape and v.shape[1:]==(4,128) and v.stride()==g.stride() and v.stride(-1)==1
    assert v.stride(0)==4*v.stride(1) and w.is_contiguous() and ape.is_contiguous()
    assert all(x.dtype==torch.float32 for x in (v,g,ape,w))
    if not cfg:return F.rms_norm((v*(g+ape).softmax(1)).sum(1),(128,),w,eps).bfloat16()
    t=torch.empty((v.shape[0],128),device=v.device,dtype=torch.bfloat16 if cfg[3] else torch.float32)
    _pool[(v.shape[0],)](v,g,ape,w,t,*cfg,v.stride(1),eps,num_warps=1,enable_fp_fusion=False)
    return t if cfg[3] else F.rms_norm(t,(128,),w,eps).bfloat16()

