# SPDX-License-Identifier: MIT
import torch
import triton
import triton.language as tl
# HY4.1 Flash: interleaved three-axis GPT-J rotary, 64 features per head.
# Copyright is retained from the AITER source above. Only BF16 inference.
@triton.jit
def _hy41_rotate64(X, Y, begin, end, cos, sin, BLOCK: tl.constexpr):
    # Load both limbs before overwriting Q. Preserve the two BF16 rounding
    # boundaries in vLLM's native GPT-J operation, including the products.
    a, b = tl.split(tl.reshape(tl.load(X + begin), (BLOCK, 32, 2)))
    a = a.to(tl.float32)
    b = b.to(tl.float32)
    c = cos[None, :].to(tl.float32)
    s = sin[None, :].to(tl.float32)
    lo = (a*c).to(tl.bfloat16).to(tl.float32) - (b*s).to(tl.bfloat16).to(tl.float32)
    hi = (b*c).to(tl.bfloat16).to(tl.float32) + (a*s).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + end, tl.reshape(tl.interleave(lo, hi), (BLOCK,64)))

@triton.jit
def _hy41_mrope_strided(P, Q, K, C, KO, PS0, PS1, QS, KS, LIMIT,
                         HS: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    tile = tl.program_id(1)
    j = tl.arange(0,32)
    # [12,10,10] interleave followed by the last two temporal pairs.
    axis = tl.where(j < 30, j % 3, 0)
    p = tl.load(P + axis*PS0 + r*PS1).to(tl.int64)
    p = tl.where(p < 0, p + LIMIT, p)
    valid = (p >= 0) & (p < LIMIT)
    idx = p * 64 + j
    cos = tl.load(C + idx, valid, 0.)
    sin = tl.load(C + idx + 32, valid, 0.)
    x = tl.arange(0,64)[None,:]
    heads = tile*BLOCK + tl.arange(0,BLOCK)[:,None]
    off = r.to(tl.int64)*QS + heads*HS + x
    _hy41_rotate64(Q,Q,off,off,cos,sin,BLOCK)
    if tile == 0:
        _hy41_rotate64(K,KO,r*KS+x,r*64+x,cos,sin,1)

def hy41_mrope_(positions, q_tail, k_tail, cache, k_out, *, block=16, warps=2):
    """q_tail aliases only the final 64 channels of Q. K is read-only."""
    n,h,d=q_tail.shape
    if not (q_tail.is_cuda and h in (16,32,64) and d==64 and block in (4,8,16,32,64)
            and h%block==0 and warps in (1,2,4,8)
            and q_tail.stride(-1)==1 and q_tail.stride(1)>=64
            and q_tail.stride(0)>=(h-1)*q_tail.stride(1)+64
            and positions.shape==(3,n) and positions.dtype in (torch.int32,torch.int64)
            and k_tail.shape==k_out.shape==(n,64) and k_tail.stride(1)==1
            and k_out.is_contiguous() and cache.ndim==2 and cache.shape[1]==64
            and cache.is_contiguous() and cache.shape[0]>0
            and q_tail.device==k_tail.device==k_out.device==positions.device==cache.device
            and q_tail.dtype==k_tail.dtype==cache.dtype==k_out.dtype==torch.bfloat16):
        raise ValueError("unsupported HY4.1 M-RoPE geometry")
    if n:
        _hy41_mrope_strided[(n,h//block)](
            positions,q_tail,k_tail,cache,k_out,*positions.stride(),q_tail.stride(0),
            k_tail.stride(0),cache.shape[0],q_tail.stride(1),block,
            num_warps=warps,enable_fp_fusion=False)
