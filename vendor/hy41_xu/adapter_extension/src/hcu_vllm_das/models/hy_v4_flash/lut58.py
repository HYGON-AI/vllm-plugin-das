# SPDX-License-Identifier: Apache-2.0
"""Only the HY4.1 main-stream BF16 shared expert SiLU, not the routed experts."""
import torch,triton
import triton.language as tl
from torch.nn import functional as F
from functools import lru_cache

@lru_cache(maxsize=2)
def activation_table(dev):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('SiLU table must be initialized before capture')
    # Use the same strided, unrounded gate input layout as SiluAndMul.forward_native.
    # One BF16 table entry for every possible 16-bit representation. No interpolation.
    bits=torch.arange(48*1536,device=dev,dtype=torch.int32).to(torch.int16)
    x=torch.zeros((48,3072),device=dev,dtype=torch.bfloat16)
    x[:,:1536].copy_(bits.view(torch.bfloat16).reshape(48,1536))
    return F.silu(x[:,:1536]).reshape(-1)[:65536].clone().contiguous()

@triton.jit
def _act58(X,Raw,LUT,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=ix//1536
    addr=row*3072+(ix%1536)
    bits=tl.load(Raw+addr,ix<N,0).to(tl.int32)&65535
    # The original SiLU output has already been rounded to BF16 by the table.
    gate=tl.load(LUT+bits).to(tl.float32)
    up=tl.load(X+addr+1536,ix<N,0.).to(tl.float32)
    tl.store(Y+ix,gate*up,ix<N)

def fused(x,lut,config):
    m=x.shape[0]
    n=m*1536
    assert x.ndim==2 and x.shape[1]==3072 and x.is_contiguous() and x.dtype==torch.bfloat16
    assert lut.device==x.device and lut.is_contiguous() and lut.numel()==65536 and lut.dtype==torch.bfloat16
    y=torch.empty((m,1536),device=x.device,dtype=x.dtype)
    tile,warps=config
    _act58[(triton.cdiv(n,tile),)](x,x.view(torch.int16),lut,y,n,tile,num_warps=warps,enable_fp_fusion=False)
    return y

