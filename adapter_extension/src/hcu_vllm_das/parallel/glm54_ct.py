# SPDX-License-Identifier: Apache-2.0
"""GLM54 EP8 CT channel INT4 with BF16 output and token INT8 inputs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expert_mm(Q, S, W, WS, Out, Counts, M, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(2)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    count = tl.load(Counts + e)
    # The route may put every token on one expert. A bounded grid handles the
    # normal small case and iterates over excess tiles with no host count read.
    for block in range(tl.program_id(1), tl.cdiv(count, BM), tl.num_programs(1)):
        row = block * BM + tl.arange(0, BM)
        acc = tl.full((BM, BN), 0, tl.int32)
        for start in range(K // BK):
            k = start * BK + tl.arange(0, BK)
            x = tl.load(Q + (e * M + row[:, None]) * K + k[None, :],
                        row[:, None] < count, other=0)
            byte = start * (BK // 2) + tl.arange(0, BK // 2)
            pair = tl.load(W + (e * N + col[:, None]) * (K // 2) + byte[None, :])
            lo = ((pair & 15).to(tl.int8) - 8).to(tl.int8)
            hi = ((pair >> 4).to(tl.int8) - 8).to(tl.int8)
            # Low nibble is the even K coordinate in compressed-tensors.
            w = tl.reshape(tl.join(lo, hi), (BN, BK))
            acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
        left = tl.load(S + e * M + row, row < count, 0.)
        right = tl.load(WS + e * N + col).to(tl.float32)
        y = acc.to(tl.float32) * left[:, None] * right[None, :]
        tl.store(Out + (e * M + row[:, None]) * N + col[None, :], y, row[:, None] < count)


def masked_mm(q, scales, w, ws, counts):
    """Use only with distinct top-k ids per token. Padding is undefined."""
    e, m, k = q.shape
    n = w.size(1)
    if (e != 32 or (k, n) not in ((6144, 4096), (2048, 6144))
            or w.shape != (e, n, k // 2) or ws.shape != (e, n, 1)
            or scales.shape != (e, m) or counts.shape != (e,)
            or q.dtype != torch.int8 or w.dtype != torch.uint8 or counts.dtype != torch.int32
            or scales.dtype != torch.float32 or ws.dtype != torch.bfloat16
            or any(t.device != q.device or not t.is_contiguous() for t in (q, w, scales, ws, counts))):
        raise ValueError("unexpected GLM54 CT layout")
    out = torch.empty((e, m, n), device=q.device, dtype=torch.bfloat16)
    bm, bn, bk = (16, 64, 128) if m <= 32 else (32, 128, 128)
    lanes = max(1, triton.cdiv(m, 32 * bm))
    _expert_mm[(n // bn, lanes, e)](q, scales, w, ws, out, counts, m, n, k, bm, bn, bk,
                                    num_warps=4, enable_fp_fusion=False)
    return out
