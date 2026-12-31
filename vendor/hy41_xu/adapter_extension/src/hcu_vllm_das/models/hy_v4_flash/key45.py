"""HCU IndexPool key RoPE, Hadamard and FP8 output. Use native BF16 rounding before FWHT."""
import torch,triton
import triton.language as tl
from triton.language.extra import libdevice
from .indexpool_triton import _fwht_round
from functools import lru_cache

@lru_cache(maxsize=4)
def tables(dev,theta,n):
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('D45 coefficients must be initialized before capture')
    z=theta**(-torch.arange(0,64,2,device=dev,dtype=torch.float32)/64)
    # The same Torch kernels used by rotate_indexer, outside the hot path.
    p=torch.arange(n,dtype=torch.float32,device=dev)[:,None]*z[None,:]
    return z,p.cos(),p.sin()

@triton.jit
def _key(X,P,Inv,C,S,Q,Y,SP:tl.constexpr,AX:tl.constexpr,
         N:tl.constexpr,ND:tl.constexpr,USE_LUT:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,128)
    k=j%32
    if ND==2:
        a=tl.where(k<30,k%3,0)
        p=tl.load(P+row*SP+a*AX).to(tl.int64)
    else:
        p=tl.load(P+row*SP).to(tl.int64)
    if USE_LUT:
        ok=(p>=0)&(p<N)
        c=tl.load(C+p*32+k,ok,0.).to(tl.float32)
        s=tl.load(S+p*32+k,ok,0.).to(tl.float32)
        # Invalid/padding coordinates are never used to address the cache.
        if tl.max(tl.where(ok,0,1)+0*k,0)>0:
            f=p.to(tl.float32)*tl.load(Inv+k)
            c=tl.where(ok,c,libdevice.cos(f))
            s=tl.where(ok,s,libdevice.sin(f))
    else:
        f=p.to(tl.float32)*tl.load(Inv+k)
        c=libdevice.cos(f)
        s=libdevice.sin(f)
    x=X+row*128
    base=tl.load(x+j,mask=j<64,other=0.).to(tl.float32)
    even=tl.load(x+64+2*k).to(tl.float32)
    odd=tl.load(x+65+2*k).to(tl.float32)
    v=tl.where(j<96,even,odd)
    w=tl.where(j<96,-odd,even)
    rope=(v*c+w*s).to(tl.bfloat16).to(tl.float32)
    r=tl.where(j<64,base,rope)
    for i in tl.static_range(7):
        r=_fwht_round(r,1<<i)
    r=r*(128.0**-0.5)
    mx=tl.maximum(tl.max(tl.abs(r),0),1.e-4)
    scale=tl.exp2(tl.ceil(tl.log2(tl.div_rn(mx,448.))))
    scale=tl.where(tl.sum((r!=r).to(tl.int32),0)>0,float("nan"),scale)
    a=tl.div_rn(r,scale)
    quant=tl.minimum(448.,tl.maximum(-448.,a))
    tl.store(Q+row*128+j,tl.where(a!=a,float("nan"),quant))
    tl.store(Y+row,scale)

def run(x,p,theta,n,option):
    assert x.is_contiguous() and x.ndim==2 and x.shape[1]==128 and x.dtype==torch.bfloat16
    assert p.ndim in (1,2) and (p.ndim==1 or p.shape[0]==3) and p.shape[-1]==x.size(0) and p.device==x.device
    q=torch.empty_like(x,dtype=torch.float8_e4m3fn)
    y=torch.empty((x.size(0),),device=x.device,dtype=torch.float32)
    inv,co,si=tables(x.device,theta,n)
    if x.size(0):
        _key[(x.size(0),)](x,p,inv,co,si,q,y,p.stride(-1),p.stride(0) if p.ndim==2 else 0,
               n,p.ndim,bool(option[0]),num_warps=option[1],enable_fp_fusion=False)
    return q,y

