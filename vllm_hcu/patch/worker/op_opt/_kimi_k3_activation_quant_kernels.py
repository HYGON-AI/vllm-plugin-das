# SPDX-License-Identifier: Apache-2.0
"""gfx938 producer/quant kernels for the pinned Triton/LightOp build.

RMS uses the verified native addition tree with a coalesced vector layout.
SiTU retains two launches: activation plus partial absmax, then tiled quant.
"""
import os
import torch
from vllm.triton_utils import tl, triton
from triton.language.extra.hip import libdevice
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_INTERPRET=tl.constexpr(os.environ.get("TRITON_INTERPRET")=="1")


@triton.jit
def _bf16_round_fp32(value):
    if not _INTERPRET:
        return value.to(tl.bfloat16).to(tl.float32)
    bits=value.to(tl.int32,bitcast=True)
    rounded=(bits+0x7fff+((bits>>16)&1))&-65536
    return rounded.to(tl.float32,bitcast=True)


@gluon.jit
def _producer_quant_vector(x, weight, y_out, q_out, scale_out, STRIDE, N: gl.constexpr,
                    EPS: gl.constexpr, KIND: gl.constexpr, BETA: gl.constexpr,
                    LINEAR_BETA: gl.constexpr, HAS_LINEAR_BETA: gl.constexpr,
                    WRITE_Y: gl.constexpr, ROUND_NORM: gl.constexpr,
                    BLOCK: gl.constexpr):
    VEC: gl.constexpr = 4 if KIND == 0 and N == 3584 else 8
    THREADS: gl.constexpr = BLOCK // VEC
    LAYOUT: gl.constexpr = gl.BlockedLayout([1,VEC],[64,1],[gl.num_warps(),1],[1,0])
    t=gl.arange(0,THREADS,layout=gl.SliceLayout(1,LAYOUT))
    v=gl.arange(0,VEC,layout=gl.SliceLayout(0,LAYOUT))
    if KIND == 0:
        lane=t%64
        logical_t=(t//64)*64+(lane%16)*4+((lane>>4)&1)*2+(lane>>5)
    else:
        logical_t=t
    col=logical_t[:,None]*VEC+v[None,:]
    row=gl.program_id(0).to(gl.int64)
    value=gl.load(x+row*STRIDE+col,col<N,other=0).to(gl.float32)
    if KIND == 0:
        squares=value*value
        total=gl.full((THREADS,),0,gl.float32,layout=gl.SliceLayout(1,LAYOUT))
        for j in gl.static_range(VEC):
            # VEC is entirely in registers; all other terms are exact zeros.
            term=gl.sum(gl.where(v[None,:]==j,squares,0),1)
            total=total+term
        total=gl.sum(total,0)
        epsilon=gl.full((),EPS,gl.float32).to(gl.bfloat16).to(gl.float32)
        variance=gl.div_rn(total,gl.full((),N,gl.float32))+epsilon
        small=variance<7.888609052210118e-31
        scaled=variance*gl.where(small,1.2676506002282294e30,1.)
        inv=gl.rsqrt(scaled)*gl.where(small,1125899906842624.,1.)
        gamma=gl.load(weight+col,col<N,other=0).to(gl.float32)
        produced=(value*gamma)*inv
    else:
        up=gl.load(x+row*STRIDE+N+col,col<N,other=0).to(gl.float32)
        capped=2*(1/(1+gl.exp(-2*(value/BETA))))-1
        produced=BETA*capped*(1/(1+gl.exp(-value)))
        if HAS_LINEAR_BETA:
            up=LINEAR_BETA*(2*(1/(1+gl.exp(-2*(up/LINEAR_BETA))))-1)
        produced=produced*up
    rounded=produced.to(gl.bfloat16).to(gl.float32)
    maximum=gl.maximum(gl.max(gl.max(gl.abs(rounded),1),0),1e-10)
    scale=maximum/127
    scaled=rounded*(127/maximum)
    quantized=gl.extra.libdevice.nearbyint(scaled).to(gl.int8)
    gl.store(q_out+row*N+col,quantized,col<N)
    gl.store(scale_out+row,scale)
    if WRITE_Y:
        gl.store(y_out+row*N+col,rounded,col<N)


@triton.jit
def _situ_partial(x,y,partial,STRIDE,N:tl.constexpr,BETA:tl.constexpr,
                  LINEAR_BETA:tl.constexpr,HAS_LINEAR_BETA:tl.constexpr,
                  TILES:tl.constexpr,TILE:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    tile=tl.program_id(1)
    col=tile*TILE+tl.arange(0,TILE)
    value=tl.load(x+row*STRIDE+col,col<N,other=0).to(tl.float32)
    up=tl.load(x+row*STRIDE+N+col,col<N,other=0).to(tl.float32)
    capped=2*tl.sigmoid(2*(value/BETA))-1
    produced=BETA*capped*tl.sigmoid(value)
    if HAS_LINEAR_BETA:
        up=LINEAR_BETA*(2*tl.sigmoid(2*(up/LINEAR_BETA))-1)
    rounded=_bf16_round_fp32(produced*up)
    tl.store(y+row*N+col,rounded,col<N)
    maximum=tl.max(tl.where(col<N,tl.abs(rounded),0),0)
    tl.store(partial+row*TILES+tile,maximum)


@triton.jit
def _situ_finish(y,partial,q,scale,N:tl.constexpr,TILES:tl.constexpr,
                 REDUCE:tl.constexpr,TILE:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    tile=tl.program_id(1)
    part=tl.arange(0,REDUCE)
    maxima=tl.load(partial+row*TILES+part,part<TILES,other=0)
    maximum=tl.maximum(tl.max(maxima,0),1e-10)
    col=tile*TILE+tl.arange(0,TILE)
    fp=tl.load(y+row*N+col,col<N,other=0).to(tl.float32)
    scaled=fp*(127/maximum)
    if _INTERPRET:
        lower=tl.floor(scaled)
        fraction=scaled-lower
        increment=(fraction>.5)|((fraction==.5)&((lower.to(tl.int32)&1)!=0))
        quantized=(lower+increment.to(tl.float32)).to(tl.int8)
    else:
        quantized=libdevice.nearbyint(scaled).to(tl.int8)
    tl.store(q+row*N+col,quantized,col<N)
    if tile==0:tl.store(scale+row,maximum/127)


def rms_quant(x,weight,y,q,scale,width,epsilon,warps):
    _producer_quant_vector[(x.shape[0],)](
        x,weight,y if y is not None else q,q,scale,x.stride(0),
        N=width,EPS=float(epsilon),KIND=0,BETA=1.,LINEAR_BETA=1.,
        HAS_LINEAR_BETA=False,WRITE_Y=y is not None,ROUND_NORM=False,
        BLOCK=triton.next_power_of_2(width),num_warps=warps,
        enable_fp_fusion=False)


def situ_quant(x,y,q,scale,width,beta,linear_beta):
    tile=2048
    tiles=triton.cdiv(width,tile)
    intermediate=y if y is not None else torch.empty_like(q,dtype=x.dtype)
    partial=torch.empty((x.shape[0],tiles),device=x.device,dtype=torch.float32)
    _situ_partial[(x.shape[0],tiles)](
        x,intermediate,partial,x.stride(0),N=width,BETA=float(beta),
        LINEAR_BETA=float(linear_beta or 1.),HAS_LINEAR_BETA=linear_beta is not None,
        TILES=tiles,TILE=tile,num_warps=4,enable_fp_fusion=False)
    _situ_finish[(x.shape[0],tiles)](
        intermediate,partial,q,scale,N=width,TILES=tiles,
        REDUCE=triton.next_power_of_2(tiles),TILE=tile,num_warps=4,
        enable_fp_fusion=False)
