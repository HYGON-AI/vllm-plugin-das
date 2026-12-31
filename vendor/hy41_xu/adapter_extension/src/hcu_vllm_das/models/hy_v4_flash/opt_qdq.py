import torch
import triton
import triton.language as tl

@triton.jit
def _group_qdq(X,Y,ROWS:tl.constexpr,BLOCK:tl.constexpr,RECIP:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<ROWS*128,0.).to(tl.float32)
    a=tl.reshape(x,(BLOCK//128,128))
    mx=tl.maximum(tl.max(tl.abs(a),axis=1),1.e-12)
    if RECIP:
        s=mx*(1./448.)
    else:
        s=tl.div_rn(mx,448.)
    codes=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(a,s[:,None]))).to(tl.float8e4nv)
    out=codes.to(tl.float32)*s[:,None]
    tl.store(Y+i,tl.reshape(out,(BLOCK,)),i<ROWS*128)

def block_qdq(x,recip=True):
    y=torch.empty_like(x)
    n=x.numel()
    _group_qdq[(triton.cdiv(n,512),)](x,y,n//128,512,recip,num_warps=2,enable_fp_fusion=False)
    return y

