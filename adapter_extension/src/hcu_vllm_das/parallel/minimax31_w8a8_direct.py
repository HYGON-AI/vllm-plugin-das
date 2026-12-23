# SPDX-License-Identifier: Apache-2.0
"""Row-major epilogue for the gfx938 W8A8 GEMM."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"])
def _gemm_direct(
    q, w, q_scale, w_scale, out, M, K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    b_ptr = q + m[None, :] * K + k[:, None]
    a_ptr = w + n[:, None] * K + k[None, :]
    acc = tl.full((BN, BM), 0, tl.int32)
    for _ in range(K // BK):
        a = tl.load(a_ptr)
        b = tl.load(b_ptr, m[None, :] < M, 0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptr += BK
        b_ptr += BK
    qs = tl.load(q_scale + m, m < M, 0.0)
    ws = tl.load(w_scale + n)
    result = acc.to(tl.float32) * (ws[:, None] * qs[None, :])
    tl.store(out + m[None, :] * N + n[:, None], result.to(tl.bfloat16), m[None, :] < M)


def scaled_mm_row_major(q, w, q_scale, w_scale):
    # Keep the original NK weight and MK activation storage. The dot layout
    # remains transposed so that K stays contiguous in both matrix operands.
    m, k = q.shape
    n = w.shape[1]
    if m <= 0 or n != 6144 or k not in (3072, 6144, 8192, 12288):
        raise ValueError("Unsupported MiniMax W8A8 projection")
    out = torch.empty((m, n), device=q.device, dtype=torch.bfloat16)
    _gemm_direct[(triton.cdiv(m, 64), n // 64)](
        q, w, q_scale, w_scale, out, m, k, n, 64, 64, 128, num_warps=4,
    )
    return out
