# SPDX-License-Identifier: Apache-2.0
"""Independent decode QKV quantization + INT8 MFMA experiment; default unused."""
import torch
import triton
import triton.language as tl


@triton.jit
def qkv_quant_mfma(X, W, WS, Y, M: tl.constexpr, N: tl.constexpr,
                   SX: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Reduce only four real rows, then expand the scales to the matrix tile.
    rows = tl.arange(0, 4)
    cols = tl.arange(0, 2048)
    x = tl.load(X + rows[:, None] * SX + cols[None, :], rows[:, None] < M, 0).to(tl.float32)
    amax = tl.max(tl.abs(x), 1)
    mi = tl.arange(0, 16)
    rowmax = tl.gather(amax, mi % 4, 0)
    inv = tl.where(rowmax == 0., 0., tl.div_rn(127., rowmax))
    scale = tl.div_rn(rowmax, 127.)
    ni = tl.program_id(0) * BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.int32)
    for base in range(tl.cdiv(2048, BK)):
        kk = base * BK + ki
        xf = tl.load(X + mi[:, None] * SX + kk[None, :],
                     (mi[:, None] < M) & (kk[None, :] < 2048), 0).to(tl.float32)
        scaled = xf * inv[:, None]
        nearest = tl.inline_asm_elementwise(
            'v_rndne_f32 $0, $1', constraints='=v,v', args=[scaled],
            dtype=tl.float32, is_pure=True, pack=1)
        q = tl.minimum(tl.maximum(nearest, -128.), 127.).to(tl.int8)
        w = tl.load(W + ni[None, :] * 2048 + kk[:, None],
                    (ni[None, :] < N) & (kk[:, None] < 2048), 0)
        acc += tl.dot(q, w)
    ws = tl.load(WS + ni, ni < N, 0)
    out = (acc.to(tl.float32) * scale[:, None]) * ws[None, :]
    tl.store(Y + mi[:, None] * N + ni[None, :], out,
             (mi[:, None] < M) & (ni[None, :] < N))


def quantized_qkv(x, w, ws, *, bn=64, bk=256, warps=4, stages=2):
    m, k = x.shape
    n = w.shape[1]
    if not (m == 4 and k == 2048 and n in (9216, 12288)
            and x.dtype == torch.bfloat16 and x.stride(1) == 1
            and w.dtype == torch.int8 and w.stride() == (1, 2048)
            and ws.dtype == torch.float32 and ws.is_contiguous()
            and ws.numel() == n and x.is_cuda
            and x.device == w.device == ws.device):
        raise ValueError('Unsupported fused decode QKV profile')
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    qkv_quant_mfma[(triton.cdiv(n, bn),)](
        x, w, ws, out, m, n, x.stride(0), bn, bk,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return out
