"""Exact finite BF16 Engram gate table with fused masking and residual update."""
import torch,triton
import triton.language as tl
def gate_value(x):
    u=x*(3072**-0.5)
    return (u.abs().clamp_min(1.e-6).sqrt()*u.sign()).sigmoid()
def make_lut(device):
    bits=torch.arange(65536,dtype=torch.int32,device=device).to(torch.int16)
    return gate_value(bits.view(torch.bfloat16)).contiguous()
@triton.jit
def _epilogue114(H,A,B,C,D,Idx,V,Inv,P,W,LUT,Out,VS,IS,T:tl.constexpr):
    row=tl.program_id(0)
    ch=tl.program_id(1)
    j=tl.program_id(2)*T+tl.arange(0,T)
    i=tl.arange(0,16)
    any_ok=tl.max((tl.load(Idx+row*IS+i)>=0).to(tl.int32),0)
    if ch==0:
        key=tl.load(A+row)
    elif ch==1:
        key=tl.load(B+row)
    elif ch==2:
        key=tl.load(C+row)
    else:
        key=tl.load(D+row)
    g=tl.load(LUT+(key.to(tl.int32)&65535)).to(tl.float32)
    v=tl.load(V+row*VS+j).to(tl.float32)
    gamma=tl.load(P+j)
    mult=tl.load(Inv+row)
    s=tl.load(W+ch*3072+j)
    addr=row*12288+ch*3072+j
    h=tl.load(H+addr).to(tl.float32)
    signal=(gamma*v)*mult
    z=((g+s)*signal).to(tl.bfloat16).to(tl.float32)
    tl.store(Out+addr,h+tl.where(any_ok!=0,z,0.))
def combine(h,sums,hashes,value,pre,scales,lut,tile,nw):
    m=h.size(0)
    assert h.shape==(m,4,3072) and h.is_contiguous() and h.dtype==value.dtype==torch.bfloat16
    assert len(sums)==4 and all(v.is_contiguous() and v.dtype==torch.bfloat16 and v.shape==(m,) for v in sums)
    assert value.shape==(m,3072) and value.stride(1)==1 and hashes.shape==(m,16) and hashes.stride(1)==1
    assert scales.shape==(4,3072) and pre.shape==(3072,) and scales.is_contiguous() and pre.is_contiguous()
    assert pre.dtype==scales.dtype==torch.float32 and lut.dtype==torch.bfloat16 and lut.numel()==65536
    out=torch.empty_like(h)
    if m:
        inv=(value.float().square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps).rsqrt()
        _epilogue114[(m,4,3072//tile)](h,*(v.view(torch.int16) for v in sums),hashes,value,inv,pre,scales,lut,out,value.stride(0),hashes.stride(0),tile,num_warps=nw,enable_fp_fusion=False)
    return out


_seen114=set()
@torch.library.custom_op("hy41_dp8::engram114",mutates_args=(),device_types="cuda")
def finish114(h:torch.Tensor,a:torch.Tensor,b:torch.Tensor,c:torch.Tensor,d:torch.Tensor,
              hashes:torch.Tensor,v:torch.Tensor,pre:torch.Tensor,scales:torch.Tensor,lut:torch.Tensor)->torch.Tensor:
    sums=[a,b,c,d]
    if (h.shape==(48,4,3072) and v.shape==(48,3072) and hashes.shape==(48,16)
            and h.is_contiguous() and h.dtype==v.dtype==torch.bfloat16
            and v.stride(1)==hashes.stride(1)==1 and all(x.is_contiguous() and x.dtype==torch.bfloat16 for x in sums)
            and torch.cuda.get_device_properties(h.device).gcnArchName.split(':')[0]=='gfx938'):
        z=combine(h,sums,hashes,v,pre,scales,lut,1024,2)
        if torch.cuda.is_current_stream_capturing() and pre.data_ptr() not in _seen114:
            _seen114.add(pre.data_ptr())
            print('D114_ENGRAM_M48',len(_seen114),flush=True)
        return z
    gates=torch.stack([gate_value(x) for x in sums],dim=1)
    val=v.float()
    signal=pre*val*(val.square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps).rsqrt()
    z=((gates.float().unsqueeze(-1)+scales)*signal.unsqueeze(1)).to(h.dtype)
    return h+z.masked_fill((hashes<0).all(-1)[:,None,None],0)
@finish114.register_fake
def _(h,a,b,c,d,hashes,v,pre,scales,lut):return torch.empty_like(h,memory_format=torch.contiguous_format)

