# SPDX-License-Identifier: Apache-2.0
"""GLM compressed KV expansion and FP32 SDPA bank preparation."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from hcu_vllm_das.parallel import glm54_ops as ops

N = 64 * 448


@triton.jit
def _kv(A, Row, Col, Latent, Y, SCALE: tl.constexpr):
    h = tl.program_id(0) % 64
    r = tl.program_id(0) // 64
    i = tl.arange(0, 256)
    c = h * 448 + i
    a = tl.load(A + r * 28672 + c, i < 192, other=0)
    b = tl.load(A + r * 28672 + c + 192)
    if SCALE:
        s = tl.load(Row + r)
        a = ((a.to(tl.float32) * s) * tl.load(Col + c, i < 192, other=0.)).to(tl.bfloat16)
        b = ((b.to(tl.float32) * s) * tl.load(Col + c + 192)).to(tl.bfloat16)
    rope = tl.load(Latent + r * 576 + 320 + i, i >= 192, other=0.)
    dst = r * 32768 + h * 256 + i
    tl.store(Y + dst, tl.where(i < 192, a, rope))
    tl.store(Y + dst + 16384, b)


def check(x, shape, dtype, device):
    if not (x.shape == shape and x.is_contiguous() and x.dtype == dtype
            and x.is_cuda and x.device == device):
        raise ValueError(f"Expected contiguous {shape} {dtype} on {device}")


def valid(a, row, col):
    m = a.shape[0]
    if not 0 < m <= 8192:
        raise ValueError("invalid M")
    check(a, (m, N), torch.int32, a.device)
    check(row, (m,), torch.float32, a.device)
    check(col, (N, 1), torch.float32, a.device)


def pack(a, latent, row=None, col=None):
    m = len(a)
    if row is None:
        if col is not None or not 0 < m <= 8192:
            raise ValueError("invalid pack args")
        check(a, (m, N), torch.bfloat16, a.device)
    else:
        valid(a, row, col)
    check(latent, (m, 576), torch.bfloat16, a.device)
    y = a.new_empty((m, 2, 64, 256), dtype=torch.bfloat16)
    _kv[(m * 64,)](a, row, col, latent, y, row is not None, num_warps=4, enable_fp_fusion=False)
    return y


def accum(latent, w):
    q, row = ops.quant(latent[:, :512])
    m = len(q)
    pad = max(32, (m + 15) // 16 * 16) - m
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
    return torch._int_mm(q, w.t())[:m], row


def expand(latent, pair):
    w, col = pair
    a, row = accum(latent, w)
    return pack(a, latent, row, col)


@triton.jit
def _cast_banks(A, B, Y, T, Total, SWA: tl.constexpr, BLOCK: tl.constexpr):
    # The source is [T,2,64,256]. Each program reads a contiguous vector.
    p = tl.program_id(0)
    t = p // (32768 // BLOCK)
    offset = (p % (32768 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    if SWA:
        if t < T:
            x = tl.load(A + t * 32768 + offset)
        else:
            x = tl.load(B + (t - T) * 32768 + offset)
    else:
        x = tl.load(A + t * 32768 + offset)
    bank = offset // 16384
    tl.store(Y + (bank * Total + t) * 16384 + offset % 16384, x.to(tl.float32))


def cast_banks(kv, window):
    for x in (kv, window):
        if x is not None and not (x.is_contiguous() and x.shape[1:] == (2,64,256)
                                  and x.is_cuda and x.dtype == torch.bfloat16 and x.device==kv.device):
            raise ValueError("expected packed BF16 KV banks")
    total = len(kv) + (0 if window is None else len(window))
    out = torch.empty((2,total,64,256),device=kv.device,dtype=torch.float32)
    _cast_banks[(total*32,)](kv,window,out,len(kv),total,window is not None,1024,num_warps=4)
    return out
