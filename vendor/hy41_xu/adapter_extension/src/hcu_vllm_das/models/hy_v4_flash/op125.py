"""Keep the checkpoint normalization and native mean. Fuse elementwise work surrounding it."""
import torch,triton
import triton.language as tl
@triton.jit
def _square125(X,Idx,Out,Row,HR):
    i=tl.program_id(0)
    j=tl.arange(0,128)
    valid=tl.load(Idx+(i//16)*HR+i%16)>=0
    x=tl.load(X+(i//16)*Row+(i%16)*96+j,(j<96)&valid,0.).to(tl.float32)
    tl.store(Out+i*96+j,x*x,j<96)
@triton.jit
def _scale125(X,Idx,Weight,Inv,Y,Row,HR,RSQRT:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,128)
    valid=tl.load(Idx+(i//16)*HR+i%16)>=0
    x=tl.load(X+(i//16)*Row+(i%16)*96+j,(j<96)&valid,0.).to(tl.float32)
    w=tl.load(Weight+(i%16)*96+j,j<96,0.)
    v=tl.load(Inv+i)
    if RSQRT:
        v=tl.rsqrt(v+1.1920928955078125e-7)
    tl.store(Y+i*96+j,x*v*w,j<96)
def lookup(x,ids,w,fuse):
    m=x.shape[0]
    assert x.shape==(m,16,96) and ids.shape==(m,16) and x.stride(1)==96 and x.stride(2)==ids.stride(1)==1
    assert w.shape==(16,96) and x.dtype==torch.bfloat16 and w.dtype==torch.float32 and w.is_contiguous()
    tmp=x.new_empty((m,16,96),dtype=torch.float32)
    y=x.new_empty((m,1536))
    if m:
        _square125[(m*16,)](x,ids,tmp,x.stride(0),ids.stride(0),num_warps=1,enable_fp_fusion=False)
        means=tmp.mean(-1,keepdim=True)
        if not fuse:means=(means+torch.finfo(torch.float32).eps).rsqrt()
        _scale125[(m*16,)](x,ids,w,means,y,x.stride(0),ids.stride(0),fuse,num_warps=1,enable_fp_fusion=False)
    return y
def prepack(parts,h):
    m=h.shape[0]
    # Preserve separate learned RMS weights. Pack eight channels in two copies.
    k=parts[:,:12288].reshape(m,4,3072).transpose(0,1).contiguous()
    q=h.transpose(0,1).contiguous()
    return k,q


import torch.nn.functional as F
_ids=set()
@torch.library.custom_op("hy41_dp8::englookup125",mutates_args=(),device_types="cuda")
def lookup125(a:torch.Tensor,ids:torch.Tensor,w:torch.Tensor)->torch.Tensor:
    if a.shape[0]==48:
        if torch.cuda.is_current_stream_capturing() and w.data_ptr() not in _ids:
            _ids.add(w.data_ptr())
            print('D125_LOOKUP48',len(_ids),flush=True)
        return lookup(a,ids,w,False)
    x=a.float().masked_fill(ids.unsqueeze(-1)<0,0)
    return (x*(x.square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps).rsqrt()*w).to(a.dtype).flatten(1)
@lookup125.register_fake
def _(a,ids,w):return a.new_empty((a.size(0),1536))
_norms=set()
@torch.library.custom_op("hy41_dp8::engnorm125",mutates_args=(),device_types="cuda")
def norm125(v:torch.Tensor,h:torch.Tensor,wk:torch.Tensor,wq:torch.Tensor)->torch.Tensor:
    if h.shape==(48,4,3072) and v.shape==(48,15360) and v.is_contiguous() and h.is_contiguous():
        k,q=prepack(v,h)
        l=torch.stack([F.rms_norm(k[i],(3072,),wk[i]) for i in range(4)])
        r=torch.stack([F.rms_norm(q[i],(3072,),wq[i]) for i in range(4)])
        out=(l*r).sum(-1)
        if torch.cuda.is_current_stream_capturing() and wk.data_ptr() not in _norms:
            _norms.add(wk.data_ptr())
            print('D125_NORM48',len(_norms),flush=True)
        return out
    z=v.split(3072,-1)
    return torch.stack([(F.rms_norm(z[i],(3072,),wk[i])*F.rms_norm(h[:,i],(3072,),wq[i])).sum(-1) for i in range(4)])
@norm125.register_fake
def _(v,h,wk,wq):return h.new_empty((4,h.shape[0]))

