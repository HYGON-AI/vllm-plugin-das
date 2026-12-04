# SPDX-License-Identifier: Apache-2.0
"""Candidate native-BF16-boundary SiLU plus Core dynamic INT8 quantization."""
import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils.int8_utils import round_int8


@triton.jit
def silu_quant_kernel(X,Q,S,A,INTERMEDIATE:tl.constexpr,DEBUG:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    gate=tl.load(X+row*1024+col).to(tl.float32)
    up=tl.load(X+row*1024+512+col).to(tl.float32)
    silu=gate/(1.0+tl.exp(-gate))
    if INTERMEDIATE:
        silu=silu.to(tl.bfloat16).to(tl.float32)
    activated=(silu*up).to(tl.bfloat16).to(tl.float32)
    amax=tl.maximum(tl.max(tl.abs(activated),axis=0),1e-10)
    q=round_int8(activated*(127/amax))
    tl.store(Q+row*512+col,q)
    tl.store(S+row,amax/127)
    if DEBUG:
        tl.store(A+row*512+col,activated)


def fused_silu_quant(x,intermediate=True):
    rows=x.shape[0]
    q=torch.empty((rows,512),device=x.device,dtype=torch.int8)
    scale=torch.empty((rows,1),device=x.device,dtype=torch.float32)
    silu_quant_kernel[(rows,)](x,q,scale,q,intermediate,False,num_warps=2,enable_fp_fusion=False)
    return q,scale
