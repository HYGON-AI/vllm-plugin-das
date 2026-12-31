"""DFly logit correction only. Preserve both BF16 boundaries and scale per row."""
import torch,triton
import triton.language as tl
from torch.nn import functional as F
from functools import lru_cache
from .correction import _encode
@lru_cache(maxsize=2)
def table(dev):
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('uncaptured initialization required')
    raw=torch.arange(65536,dtype=torch.int32,device=dev).to(torch.int16)
    return F.silu(raw.view(torch.bfloat16)).contiguous()
@triton.jit
def _join109(H,E,Y):
    row=tl.program_id(0)
    j=tl.arange(0,8192)
    a=tl.load(H+row*3072+j,j<3072,0.)
    b=tl.load(E+row*3072+(j-3072),(j>=3072)&(j<6144),0.)
    v=tl.where(j<3072,a,b).to(tl.float32)
    tl.store(Y+row*6144+j,_encode(v,False),j<6144)
@triton.jit
def _silu109(G,U,L,Y,GS,US):
    row=tl.program_id(0)
    j=tl.arange(0,4096)
    valid=j<3072
    ix=tl.load(G+row*GS+j,valid,0).to(tl.int32)&65535
    up=tl.load(U+row*US+j,valid,0.).to(tl.float32)
    sw=tl.load(L+ix).to(tl.float32)
    val=(sw*up).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+row*3072+j,_encode(val,False),valid)
def join(h,e,nw=4):
    m,n=h.shape
    assert n==3072 and h.shape==e.shape and h.is_contiguous() and e.is_contiguous()
    assert h.dtype==e.dtype==torch.bfloat16
    y=h.new_empty((m,6144))
    _join109[(m,)](h,e,y,num_warps=nw,enable_fp_fusion=False)
    return y
def act(g,u,lut,nw=4):
    m,n=g.shape
    assert n==3072 and u.shape==g.shape and g.stride(1)==u.stride(1)==1 and u.dtype==g.dtype==torch.bfloat16
    y=g.new_empty((m,n))
    _silu109[(m,)](g.view(torch.int16),u,lut,y,g.stride(0),u.stride(0),num_warps=nw,enable_fp_fusion=False)
    return y


_seen109=set()
@torch.library.custom_op("hy41_dp8::corr109",mutates_args=(),device_types="cuda")
def project(h:torch.Tensor,e:torch.Tensor,merged:torch.Tensor,down:torch.Tensor,lut:torch.Tensor)->torch.Tensor:
    assert h.shape==e.shape==(2,3072)
    assert merged.shape==(6144,6144) and down.shape==(128,3072)
    inp=join(h,e,8)
    g,u=F.linear(inp,merged).split(3072,dim=-1)
    out=F.linear(act(g,u,lut,4),down)
    if torch.cuda.is_current_stream_capturing() and h.shape[0] not in _seen109:
        _seen109.add(h.shape[0])
        print('D109_DFLY_CORR_M2',flush=True)
    return out
@project.register_fake
def _(h,e,merged,down,lut):return h.new_empty((h.shape[0],128))

