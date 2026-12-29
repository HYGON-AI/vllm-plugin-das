# SPDX-License-Identifier: Apache-2.0
"""HY4 Flash gfx938 experiment. Preserve the compiled gate rounding boundary."""
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['n'])
def _engram_gate_residual(H, I, D0, D1, D2, D3, S, V, G, R, Out, n,
                          WIDTH:tl.constexpr, HEADS:tl.constexpr, I0:tl.constexpr, I1:tl.constexpr,
                          SCALE:tl.constexpr, ROWS:tl.constexpr, COLS:tl.constexpr):
    t = tl.program_id(0)*ROWS + tl.arange(0,ROWS)
    c = tl.program_id(1)
    j = tl.program_id(2)*COLS + tl.arange(0,COLS)
    k = tl.arange(0,HEADS)
    live = t < n
    valid = live[:,None] & (j[None,:] < WIDTH)
    ids = tl.load(I+t[:,None]*I0+k[None,:]*I1,live[:,None],other=-1)
    active = tl.max(ids,1) >= 0
    dot = tl.where(c==0,D0,tl.where(c==1,D1,tl.where(c==2,D2,D3)))
    d = tl.load(dot+t, live, other=0.).to(tl.float32)*SCALE
    signed = tl.sqrt_rn(tl.maximum(tl.abs(d),1.e-6,tl.PropagateNan.ALL))*((d>0.).to(tl.float32)-(d<0.).to(tl.float32))
    weight = tl.sigmoid(signed).to(tl.bfloat16).to(tl.float32)
    s = tl.load(S+c*WIDTH+j,j<WIDTH,other=0.).to(tl.float32)
    g = tl.load(G+j,j<WIDTH,other=0.).to(tl.float32)
    v = tl.load(V+t[:,None]*WIDTH+j[None,:],valid,other=0.).to(tl.float32)
    inv = tl.load(R+t,live,other=0.).to(tl.float32)
    update = (weight[:,None]+s[None,:])*((g[None,:]*v)*inv[:,None])
    index = (4*t[:,None]+c)*WIDTH+j[None,:]
    old = tl.load(H+index,valid,other=0.).to(tl.float32)
    tl.store(Out+index,old+tl.where(active[:,None],update,0.),valid)

import os
import torch
from vllm.utils.torch_utils import direct_register_custom_op

_seen = False
def _run(h: torch.Tensor, ids: torch.Tensor, d0: torch.Tensor, d1: torch.Tensor,
         d2: torch.Tensor, d3: torch.Tensor, scales: torch.Tensor, value: torch.Tensor,
         gamma: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    global _seen
    rows=h.shape[0]
    dots=(d0,d1,d2,d3)
    assert h.shape==(rows,4,3072) and h.dtype==torch.bfloat16 and h.is_contiguous()
    assert ids.shape==(rows,16) and ids.dtype in (torch.int32,torch.int64)
    assert value.shape==(rows,3072) and value.dtype==torch.bfloat16
    assert all(d.shape==(rows,) and d.dtype==torch.bfloat16 for d in dots)
    assert scales.shape==(4,3072) and gamma.shape==(3072,) and inverse.shape==(rows,1)
    assert all(t.device==h.device and t.is_contiguous() for t in (*dots,scales,value,gamma,inverse))
    output=torch.empty_like(h)
    if rows:
        _engram_gate_residual[(triton.cdiv(rows,8),4,3)](
            h,ids,*dots,scales,value,gamma,inverse,output,rows,3072,16,*ids.stride(),
            3072**-.5,8,1024,enable_fp_fusion=False,num_warps=4)
    if not _seen and rows>=8192 and not torch.cuda.is_current_stream_capturing():
        print('HY4 Engram fused epilogue pid=%d rows=%d'%(os.getpid(),rows),flush=True)
        _seen=True
    return output

def _fake(h, ids, d0, d1, d2, d3, scales, value, gamma, inverse):
    return torch.empty_like(h)

direct_register_custom_op(op_name='hy4_flash_engram_residual29',op_func=_run,
                          mutates_args=[],dispatch_key='CUDA',fake_impl=_fake)
