# SPDX-License-Identifier: Apache-2.0
"""Greedy TP1 DFly5, masked writeback and slot scaling. No score pruning."""
import torch
import triton
import triton.language as tl
from .correction import _encode

_seen = set()


def _receipt(n, label):
    if torch.cuda.is_current_stream_capturing() and (n,label) not in _seen:
        print("D8_DFLY90", label, n, flush=True)
        _seen.add((n,label))


@triton.jit
def _store5(A, B, C, D, E, Active, Out, N: tl.constexpr):
    i = tl.arange(0, 8)
    valid = i < N
    active = tl.load(Active+i, valid, other=0).to(tl.int1)
    a = tl.load(A+i, valid, other=0)
    b = tl.load(B+i, valid, other=0)
    c = tl.load(C+i, valid, other=0)
    d = tl.load(D+i, valid, other=0)
    e = tl.load(E+i, valid, other=0)
    tl.store(Out+5*i, tl.where(active,a,-1), valid)
    tl.store(Out+5*i+1, tl.where(active,b,-1), valid)
    tl.store(Out+5*i+2, tl.where(active,c,-1), valid)
    tl.store(Out+5*i+3, tl.where(active,d,-1), valid)
    tl.store(Out+5*i+4, tl.where(active,e,-1), valid)


@torch.library.custom_op("hy41_d90::store5", mutates_args={"out"}, device_types="cuda")
def store5(a:torch.Tensor, b:torch.Tensor, c:torch.Tensor, d:torch.Tensor,
           e:torch.Tensor, active:torch.Tensor, out:torch.Tensor) -> None:
    n = active.numel()
    assert active.dtype == torch.bool and active.shape == (n,) and active.is_contiguous()
    assert out.device == active.device and out.dtype == torch.int64
    assert 1 <= n <= 8 and out.shape == (n,5) and out.is_contiguous()
    for x in (a,b,c,d,e):
        assert x.dtype == torch.int64 and x.shape == (n,) and x.is_contiguous() and x.device == out.device
    _receipt(n,'write5')
    _store5[(1,)](a,b,c,d,e,active,out,n,num_warps=1)


@store5.register_fake
def _fake_store(a,b,c,d,e,active,out):
    return None


@triton.jit
def _scaled(X, Scale, Y):
    r = tl.program_id(0)
    ix = r*128 + tl.arange(0,128)
    x = tl.load(X+ix).to(tl.float32)
    s = tl.load(Scale).to(tl.float32)
    u = (x*s).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+ix, _encode(u,False))


@torch.library.custom_op("hy41_d90::scaled128", mutates_args=(), device_types="cuda")
def scaled128(x:torch.Tensor, scale:torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.shape[1] == 128 and x.is_contiguous()
    assert scale.numel() == 1 and x.dtype == scale.dtype == torch.bfloat16
    assert x.device == scale.device and 1 <= x.shape[0] <= 8
    _receipt(x.shape[0],'scaled128')
    y = torch.empty_like(x)
    _scaled[(x.shape[0],)](x,scale,y,num_warps=1,enable_fp_fusion=False)
    return y


@scaled128.register_fake
def _fake_scaled(x,scale):
    return torch.empty_like(x)
