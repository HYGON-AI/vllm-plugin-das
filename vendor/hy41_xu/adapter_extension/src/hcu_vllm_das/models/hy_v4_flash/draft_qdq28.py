# SPDX-License-Identifier: MIT
"""HY4.1 DraftFP8 per-tensor BF16→E4M3FN→BF16. Keep the upstream GEMM and sampling."""
import torch
import triton
import triton.language as tl
from functools import lru_cache

@triton.jit
def _amax(X, AM, T:tl.constexpr):
    i=tl.program_id(0)*T+tl.arange(0,T)
    a=tl.load(X+i).to(tl.float32)
    mx=tl.max(tl.where(a!=a,float("inf"),tl.abs(a)),0)
    tl.store(AM+tl.program_id(0),mx)

@triton.jit
def _apply(X, AM, Y, N:tl.constexpr, T:tl.constexpr, P:tl.constexpr, DIV:tl.constexpr):
    t=tl.program_id(0)
    col=tl.arange(0,P)
    v=tl.load(AM+col, col<N, other=0.)
    mx=tl.maximum(tl.max(v,0),1.e-12)
    if DIV:
        scale=tl.div_rn(mx,448.)
    else:
        scale=mx*(1./448.)
    ix=t*T+tl.arange(0,T)
    x=tl.load(X+ix).to(tl.float32)
    code=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(x,scale))).to(tl.float8e4nv)
    tmp=code.to(tl.float32)*scale
    tl.store(Y+ix,tl.where(mx==float("inf"),float("nan"),tmp))

def candidate(x,tile,warps,div):
    n=x.numel()
    assert x.is_contiguous() and x.is_cuda and x.dtype==torch.bfloat16
    assert tile in (1024,2048,4096,8192) and n>0 and n%tile==0
    nt=n//tile
    p=max(64,triton.next_power_of_2(nt))
    assert p<=1024
    partial=torch.empty((nt,),dtype=torch.float32,device=x.device)
    y=torch.empty_like(x)
    _amax[(nt,)](x,partial,tile,num_warps=warps,enable_fp_fusion=False)
    _apply[(nt,)](x,partial,y,nt,tile,p,div,num_warps=warps,enable_fp_fusion=False)
    return y

@lru_cache(None)
def _plans():
    from .dfly28_plan import PICKS
    return PICKS

_seen=set()
@torch.library.custom_op("hy41_d28::qdq",mutates_args=(),device_types="cuda")
def select(x:torch.Tensor)->torch.Tensor:
    from .mixed_channel import qdq
    rows=x.numel()//x.shape[-1]
    key=(rows,x.shape[-1])
    plan=_plans().get(key)
    if plan is None or x.dtype!=torch.bfloat16 or x.numel()==0 or torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]!="gfx938":
        return qdq(x.reshape(1,-1)).view_as(x)
    if torch.cuda.is_current_stream_capturing() and key not in _seen:
        _seen.add(key)
        print("D8_DFLY28_QDQ",rows,x.shape[-1],flush=True)
    return candidate(x,*plan)

@select.register_fake
def _fake(x):
    return torch.empty_like(x,memory_format=torch.contiguous_format)

