# SPDX-License-Identifier: Apache-2.0
"""Fixed existing HC kernels; no tensor retention or weight quantization."""
from vllm.triton_utils import triton, tl

@triton.jit
def hc_scalar_injection_norm(B,R,I,W,O,Y,SB:tl.constexpr,SR:tl.constexpr,
    SI:tl.constexpr,SO:tl.constexpr,SY:tl.constexpr,SHARED:tl.constexpr,EPS:tl.constexpr):
    pid=tl.program_id(0);row=pid//4;stream=pid%4
    dims=tl.arange(0,4)[:,None]*512+tl.arange(0,512)[None,:]
    residual=tl.load(R+row*SR+stream*2048+dims).to(tl.float32)
    injection=tl.load(I+row*SI+stream).to(tl.float32)
    block=tl.load(B+row*SB+dims).to(tl.float32)
    injection=2.0*tl.sigmoid(injection/4)
    combined=(residual+block*injection).to(O.dtype.element_ty)
    tl.store(O+row*SO+stream*2048+dims,combined)
    value=combined.to(tl.float32)
    square_sum=tl.sum(tl.sum(value*value,axis=1),axis=0)
    inv=tl.rsqrt(square_sum/2048+EPS)
    wd=dims if SHARED else stream*2048+dims
    weight=tl.load(W+wd).to(tl.float32)
    normalized=value*inv
    normalized+=normalized*weight
    tl.store(Y+row*SY+stream*2048+dims,normalized)

@triton.jit
def hc_gate_linear(X,G,Y,SX:tl.constexpr,SG:tl.constexpr,M:tl.constexpr):
    row=tl.program_id(0);cols=tl.arange(0,2048)
    acc=tl.zeros((2048,),tl.float32)
    for stream in tl.static_range(4):
        offset=stream*2048+cols
        gate=tl.load(G+row*SG+offset).to(tl.float32)
        value=tl.load(X+row*SX+offset).to(tl.float32)
        acc+=tl.sigmoid(gate)*value
    tl.store(Y+row*2048+cols,acc*0.25)
