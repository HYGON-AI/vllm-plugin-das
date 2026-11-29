"""Low-M FP8 projection using row-major weights on gfx938."""

import torch
import triton
import triton.language as tl


@triton.jit
def _qwen27b_small_m_fp8(
    a, w, a_scale, w_scale, y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    ax = a.to(tl.pointer_type(tl.uint8))
    wx = w.to(tl.pointer_type(tl.uint8))
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        kk = block * BK + rk
        x = tl.load(ax + rows[:, None] * K + kk[None, :], rows[:, None] < M, 0)
        z = tl.load(wx + cols[:, None] * K + kk[None, :], cols[:, None] < N, 0)
        acc = tl.dot(
            x.to(a.dtype.element_ty, bitcast=True),
            tl.trans(z.to(w.dtype.element_ty, bitcast=True)),
            acc,
        )
    sx = tl.load(a_scale + rows, rows < M, 0)
    sw = tl.load(w_scale + cols, cols < N, 0)
    tl.store(y + rows[:, None] * N + cols[None, :],
             acc * sx[:, None] * sw[None, :],
             (rows[:, None] < M) & (cols[None, :] < N))


def row_major_fp8(a, weight, a_scale, w_scale, out_dtype=torch.bfloat16):
    m, k = a.shape
    n = weight.shape[0]
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    _qwen27b_small_m_fp8[(triton.cdiv(n, 64),)](
        a, weight, a_scale, w_scale, out, m, n, k,
        max(16, triton.next_power_of_2(m)), 64, 256,
        num_warps=4, num_stages=2, matrix_instr_nonkdim=16, kpack=2,
    )
    return out
