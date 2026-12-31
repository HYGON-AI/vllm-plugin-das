# SPDX-License-Identifier: Apache-2.0
"""DP8 HY4.1 IndexPool: position tables scoped to one decode forward."""
import torch
_d8_seen=set()
def _hit(k):
    if k not in _d8_seen:
        _d8_seen.add(k)
        print('D8_FUSE',k,flush=True)

import triton
import triton.language as tl
from .indexpool_triton import _fwht_round

def metadata(context, km, tokens, ratio, make):
    # Cache derived read-only tensors; never reuse page tables or tail writes.
    starts,lens=km.query_start_loc,km.seq_lens
    if not (tokens>0 and starts.is_contiguous() and lens.is_contiguous()):
        return make(starts,lens,tokens,ratio)
    stream=torch.cuda.current_stream(starts.device).cuda_stream
    cache=context.additional_kwargs.setdefault('hy41_d8_index_meta',{})
    key=(id(context),starts.data_ptr(),lens.data_ptr(),tokens,starts.numel(),lens.numel(),ratio,stream)
    if key not in cache:
        cache[key]=(starts,lens,make(starts,lens,tokens,ratio))
    _hit("index_meta")
    return cache[key][2]

def rotation_tables(pos,theta):
    from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
    inv=theta**(-torch.arange(0,64,2,device=pos.device,dtype=torch.float32)/64)
    if pos.ndim==1:
        freq=pos.float()[:,None]*inv
    else:
        freq=apply_interleaved_rope(pos.float()[:,:,None]*inv,(12,10,10))
    freq=torch.cat((freq,freq),-1)
    return freq.cos(),freq.sin()

def factors(context,pos,theta):
    stream=torch.cuda.current_stream(pos.device).cuda_stream
    cache=context.additional_kwargs.setdefault('hy41_d8_index_rotary',{})
    key=(id(context),pos.data_ptr(),tuple(pos.shape),tuple(pos.stride()),pos.dtype,pos.device,theta,stream)
    if key not in cache:
        cache[key]=(pos,rotation_tables(pos,theta))
    return cache[key][1]

@triton.jit
def _rotate_fwht(X,C,S,Q,Scale,ROW:tl.constexpr,HEAD:tl.constexpr,H:tl.constexpr):
    i=tl.program_id(0)
    row=i//H
    head=i%H
    j=tl.arange(0,128)
    phase=j%32
    base=X+row*ROW+head*HEAD
    orig=tl.load(base+j,mask=j<64,other=0.).to(tl.float32)
    even=tl.load(base+64+2*phase).to(tl.float32)
    odd=tl.load(base+65+2*phase).to(tl.float32)
    c=tl.load(C+row*64+(j%64))
    s=tl.load(S+row*64+(j%64))
    a=tl.where(j<96,even,odd)
    b=tl.where(j<96,-odd,even)
    rot=(a*c+b*s).to(tl.bfloat16).to(tl.float32)
    x=tl.where(j<64,orig,rot)
    for bit in tl.static_range(7):
        x=_fwht_round(x,1<<bit)
    x=x*(128.0**-0.5)
    magnitude=tl.maximum(tl.max(tl.abs(x),0),1.e-4)
    scale=tl.exp2(tl.ceil(tl.log2(tl.div_rn(magnitude,448.))))
    scale=tl.where(tl.sum((x!=x).to(tl.int32),0)>0,float("nan"),scale)
    scaled=tl.div_rn(x,scale)
    q=tl.minimum(tl.maximum(scaled,-448.),448.)
    tl.store(Q+i*128+j,tl.where(scaled!=scaled,float("nan"),q))
    tl.store(Scale+i,scale)

def rotated(x,cs):
    _hit("index_rotate")
    h=x.shape[1] if x.ndim==3 else 1
    n=x.shape[0]
    c,s=cs
    assert x.shape[-1]==128 and x.ndim in (2,3) and x.stride(-1)==1
    assert x.dtype==torch.bfloat16 and c.shape==s.shape==(n,64)
    assert c.is_contiguous() and s.is_contiguous() and c.device==s.device==x.device
    q=torch.empty((n*h,128),dtype=torch.float8_e4m3fn,device=x.device)
    scales=torch.empty(n*h,device=x.device,dtype=torch.float32)
    if n:
        _rotate_fwht[(n*h,)](x,c,s,q,scales,x.stride(0),x.stride(1) if h>1 else 0,h,
                            num_warps=4,enable_fp_fusion=False)
    return q,scales

