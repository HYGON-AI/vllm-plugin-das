# SPDX-License-Identifier: Apache-2.0
"""Single-row decode. Keep the original row then channel scaling order."""
import triton
import triton.language as tl
import torch
from .. import glm54_ops as ops, glm54_lt as lt


@triton.jit
def _single(X,W,R,C,Y,K:tl.constexpr,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    d=tl.arange(0,STRIDE)
    x=tl.load(X+d,d<K,0).to(tl.int32)
    w=tl.load(W+row*K+d,d<K,0).to(tl.int32)
    v=tl.sum(x*w,axis=0).to(tl.float32)
    tl.store(Y+row,((v*tl.load(R))*tl.load(C+row)).to(tl.bfloat16))


@triton.jit
def _small_mm(X, W, Row, Channel, Y, M, N: tl.constexpr, K: tl.constexpr):
    i = tl.arange(0, 16)
    j = tl.program_id(0) * 64 + tl.arange(0, 64)
    dot = tl.full((16, 64), 0, tl.int32)
    for k in range(K // 128):
        col = k * 128 + tl.arange(0, 128)
        x = tl.load(X + i[:, None] * K + col[None, :], i[:, None] < M, 0)
        w = tl.load(W + j[:, None] * K + col[None, :])
        dot = tl.dot(x, tl.trans(w), dot, out_dtype=tl.int32)
    row = tl.load(Row + i, i < M, 0.)
    channel = tl.load(Channel + j)
    value = dot.to(tl.float32) * row[:, None] * channel[None, :]
    tl.store(Y + i[:, None] * N + j[None, :], value, i[:, None] < M)


def project(x,pair,*,swiglu=False):
    w,c=pair
    n,k=w.shape
    if (1 < len(x) <= 16 and (n,k) in lt.PREFERRED and n != 6144 and not swiglu
            and x.shape[1:] == (k,) and w.is_contiguous() and c.is_contiguous()):
        codes, row = ops.quant(x)
        out = x.new_empty(len(x), n)
        _small_mm[(n//64,)](codes, w, row, c, out, len(x), n, k, enable_fp_fusion=False)
        return out
    if len(x)!=1 or (n,k) not in lt.PREFERRED:
        return ops.project(x,pair,swiglu=swiglu)
    if n==6144:
        # Only these three shapes were bit-exact in the Lt comparison.
        if lt.solution(x.device,1,n,k)==lt.PREFERRED[n,k]:
            return lt.project(x,pair,swiglu=swiglu)
        return ops.project(x,pair,swiglu=swiglu)
    if swiglu or x.shape!=(1,k) or not w.is_contiguous() or not c.is_contiguous():
        return ops.project(x,pair,swiglu=swiglu)
    codes,row=ops.quant(x)
    out=x.new_empty(1,n)
    _single[(n,)](codes,w,row,c,out,k,triton.next_power_of_2(k),num_warps=4,enable_fp_fusion=False)
    return out
