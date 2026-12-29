# SPDX-License-Identifier: Apache-2.0
"""PCP4 iHC stage1 candidates. Preserve K order, BF16 rounding and FP32 sums."""
import triton
import triton.language as tl


@triton.jit
def _ihc29_post_pre(
    x_ptr, residual_ptr, post_ptr, w_ptr, out_residual_ptr, mix_ptr, ss_ptr,
    N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # Rows are guarded at dispatch. The largest offset at 10240 rows is
    # 125829119 BF16 elements, even when a final CTA is partly masked.
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    keep = row < N
    col = tl.arange(0, BLOCK_N)
    lane = tl.arange(0, 128)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Move the gate load out of the K loop. Each channel is exactly 24 tiles.
    # Do not interchange channel and tile loops; the dot/ss order is observable.
    for channel in tl.static_range(4):
        gate = tl.load(post_ptr + row * 4 + channel, mask=keep, other=0.).to(tl.float32)
        for d0 in range(0, 3072, 128):
            d = d0 + lane
            k = channel * 3072 + d
            residual = tl.load(residual_ptr + row[:, None] * 12288 + k[None, :],
                               mask=keep[:, None], other=0.)
            x = tl.load(x_ptr + row[:, None] * 3072 + d[None, :],
                        mask=keep[:, None], other=0.)
            y = (gate[:, None] * x.to(tl.float32) + residual.to(tl.float32)).to(tl.bfloat16)
            tl.store(out_residual_ptr + row[:, None] * 12288 + k[None, :],
                     y, mask=keep[:, None])
            # The packed weight stride stays 32, with columns 16:32 unused.
            w = tl.load(w_ptr + k[:, None] * 32 + col[None, :])
            acc += tl.dot(y, w)
            yf = y.to(tl.float32)
            sum_sq += tl.sum(yf * yf, axis=1)
    tl.store(mix_ptr + row[:, None] * 16 + col[None, :],
             acc, mask=keep[:, None] & (col[None, :] < 16))
    tl.store(ss_ptr + row, sum_sq, mask=keep)


@triton.jit
def _ihc29_pre(
    x_ptr, w_ptr, mix_ptr, ss_ptr, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    keep = row < N
    col = tl.arange(0, BLOCK_N)
    lane = tl.arange(0, 64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, 12288, 64):
        k = k0 + lane
        x = tl.load(x_ptr + row[:, None] * 12288 + k[None, :],
                    mask=keep[:, None], other=0.)
        w = tl.load(w_ptr + k[:, None] * 32 + col[None, :])
        acc += tl.dot(x, w)
        xf = x.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
    tl.store(mix_ptr + row[:, None] * 16 + col[None, :],
             acc, mask=keep[:, None] & (col[None, :] < 16))
    tl.store(ss_ptr + row, sum_sq, mask=keep)
