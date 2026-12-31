"""HY4 gfx938 decode. Pair independent Q and KV rows without concatenating them."""
import torch
import triton
import triton.language as tl
from .token8 import _tokenize
@triton.jit
def paired103(X,KV,QW,KW,Norm,Q,S,KN,PE,XS,KS,QEPS,KEPS,ROWS:tl.constexpr):
    bid=tl.program_id(0)
    if bid<ROWS:
        j=tl.arange(0,1024)
        x=tl.load(X+bid*XS+j).to(tl.float32)
        w=tl.load(QW+j).to(tl.float32)
        m=tl.sum(x*x,0)*(1./1024.)
        a=(x*tl.rsqrt(m+QEPS)).to(tl.bfloat16)
        y=(a.to(tl.float32)*w).to(tl.bfloat16)
        tl.store(Norm+bid*1024+j,y)
        _tokenize(y,Q,S,bid,j,1024)
    else:
        row=bid-ROWS
        c=tl.arange(0,512)
        v=tl.load(KV+row*KS+c).to(tl.float32)
        w2=tl.load(KW+c).to(tl.float32)
        mean=tl.sum(v*v,0)*(1./512.)
        z=(v*tl.rsqrt(mean+KEPS)).to(tl.bfloat16)
        tl.store(KN+row*512+c,z.to(tl.float32)*w2)
        j2=tl.arange(0,64)
        tl.store(PE+row*64+j2,tl.load(KV+row*KS+512+j2))
def allocate103(x):
    n=x.shape[0]
    return (x.new_empty((n,1024)),x.new_empty((n,1024),dtype=torch.float8_e4m3fn),
            x.new_empty((n,1),dtype=torch.float32),x.new_empty((n,512)),x.new_empty((n,64)))
def paired(a,b,qw,kw,qeps,keps):
    n=a.shape[0]
    assert a.shape==(n,1024) and b.shape==(n,576) and a.stride(1)==b.stride(1)==1
    assert qw.shape==(1024,) and kw.shape==(512,) and kw.is_contiguous() and qw.is_contiguous()
    assert a.device==b.device==qw.device==kw.device and a.dtype==b.dtype==kw.dtype==qw.dtype==torch.bfloat16
    out=allocate103(a)
    if n:
        paired103[(2*n,)](a,b,qw,kw,*out,a.stride(0),b.stride(0),qeps,keps,n,num_warps=4,enable_fp_fusion=False)
    return out


_seen103=set()
@torch.library.custom_op("hy41_dp8::qkv103",mutates_args=(),device_types="cuda")
def input103(x:torch.Tensor,w:torch.Tensor,qw:torch.Tensor,kw:torch.Tensor,qe:float,ke:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    from .bind80 import qkv80
    from .roc80 import call
    from .token8 import normq
    from vllm.model_executor.layers.hy41_fast import rms_hy41
    if (x.shape==(12,3072) and w.shape==(1600,3072) and x.is_contiguous()
        and w.is_contiguous() and x.dtype==w.dtype==torch.bfloat16 and x.device==w.device
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]=='gfx938'):
        z=call(x,w,1600,3072,'TN',24313)
        a,b=z.split((1024,576),dim=1)
        out=paired(a,b,qw,kw,qe,ke)
        if torch.cuda.is_current_stream_capturing() and w.data_ptr() not in _seen103:
            _seen103.add(w.data_ptr())
            print('D103_CAPTURE_M12_TN24313',len(_seen103),flush=True)
        return out
    a,b=qkv80(x,w).split((1024,576),dim=1)
    v,y,scale=normq(a,qw,qe)
    return v,y,scale,rms_hy41(b[:,:512],kw,ke),b[:,512:].contiguous().clone()
@input103.register_fake
def _(x,w,qw,kw,qe,ke):
    return allocate103(x)

