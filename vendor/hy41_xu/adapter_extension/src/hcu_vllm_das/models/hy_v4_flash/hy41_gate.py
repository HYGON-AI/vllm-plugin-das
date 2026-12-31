# SPDX-License-Identifier: MIT
"""HY4.1 BF16 gated output, per-group FP8 E4M3FN round trip."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _hy41_gate_qdq(X, G, Y, BLOCK:tl.constexpr):
    offsets=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+offsets).to(tl.float32)
    g=tl.load(G+offsets).to(tl.float32)
    # Both BF16 rounding points are intentional.
    gate=tl.div_rn(1.,1.+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    value=(x*gate).to(tl.bfloat16).to(tl.float32)
    a=tl.reshape(value,(BLOCK//128,128))
    scale=tl.maximum(tl.max(tl.abs(a),axis=1),1.e-12)*(1./448.)
    codes=tl.minimum(448.,tl.maximum(-448.,tl.div_rn(a,scale[:,None]))).to(tl.float8e4nv)
    tl.store(Y+offsets,tl.reshape(codes.to(tl.float32)*scale[:,None],(BLOCK,)))


def hy41_gate_qdq(x,g,block=1024,warps=4):
    if not (x.is_cuda and x.device==g.device and x.dtype==g.dtype==torch.bfloat16
            and x.ndim==2 and x.shape==g.shape and x.shape[1] in (4096,8192,16384)
            and x.is_contiguous() and g.is_contiguous() and block in (256,512,1024,2048)
            and warps in (1,2,4,8)):
        raise ValueError("Unsupported layout for gated E4M3FN projection")
    out=torch.empty_like(x)
    if x.numel():
        _hy41_gate_qdq[(x.numel()//block,)](x,g,out,block,num_warps=warps,enable_fp_fusion=False)
    return out
