# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
)

from .tiles import FP8


def triton_call(args, tile):
    a, w, sa, sw, _, _ = args
    m, k = a.shape
    n = w.shape[1]
    tm, tn, tk, warps, stages = tile
    result = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(m, tm) * triton.cdiv(n, tn),)
    scaled_mm_kernel[grid](
        a,
        w,
        sa,
        sw,
        result,
        None,
        m,
        n,
        k,
        *a.stride(),
        *w.stride(),
        *result.stride(),
        tl.float32,
        BLOCK_SIZE_M=tm,
        BLOCK_SIZE_N=tn,
        BLOCK_SIZE_K=tk,
        BLOCK_SIZE_SCALE_A=tm,
        BLOCK_SIZE_SCALE_B=tn,
        USE_TD=False,
        B_T=True,
        num_warps=warps,
        num_stages=stages,
    )
    return result


@triton.jit
def _split_gemm(
    a,
    w,
    out,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    steps: tl.constexpr,
):
    row = tl.program_id(0) * tm + tl.arange(0, tm)
    col = tl.program_id(1) * tn + tl.arange(0, tn)
    shard = tl.program_id(2)
    offset = shard * steps * tk + tl.arange(0, tk)
    result = tl.zeros((tm, tn), tl.float32)
    remaining = tl.maximum(0, tl.minimum(steps, k // tk - shard * steps))
    for step in range(remaining):
        inner = offset + step * tk
        aa = tl.load(a + row[:, None] * k + inner[None, :])
        ww = tl.load(w + col[None, :] * k + inner[:, None])
        result = tl.dot(aa, ww, result)
    tl.store(
        out + (shard * m + row[:, None]) * n + col[None, :],
        result,
        (row[:, None] < m) & (col[None, :] < n),
    )


@triton.jit
def _reduce_split(
    x,
    sa,
    sw,
    y,
    m: tl.constexpr,
    n: tl.constexpr,
    parts: tl.constexpr,
    block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = i < m * n
    value = tl.full((block,), 0, tl.float32)
    for p in tl.static_range(parts):
        value += tl.load(x + p * m * n + i, mask, 0)
    row_scale = tl.load(sa + i // n, mask, 0)
    col_scale = tl.load(sw + i % n, mask, 0)
    tl.store(y + i, value * row_scale * col_scale, mask)


def split(args, tile, parts):
    a, w, sa, sw, _, _ = args
    m, k = a.shape
    n = w.shape[1]
    tm, tn, tk, warps, stages = tile
    assert m % tm == n % tn == k % tk == 0
    partial = torch.empty((parts, m, n), dtype=torch.float32, device=a.device)
    output = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    _split_gemm[(triton.cdiv(m, tm), triton.cdiv(n, tn), parts)](
        a,
        w,
        partial,
        m,
        n,
        k,
        tm,
        tn,
        tk,
        triton.cdiv(k, parts * tk),
        num_warps=warps,
        num_stages=stages,
    )
    _reduce_split[(triton.cdiv(m * n, 512),)](partial, sa, sw, output, m, n, parts, 512)
    return output


def scaled_mm_impl(stock, log, tuned=None):
    """Dispatch an individual ChannelWiseTorchFP8ScaledMMLinearKernel."""

    def apply_scaled_mm(*, A, B, As, Bs, out_dtype, bias, output_shape):
        def fallback(a=A, sa=As, shape=output_shape):
            return stock(
                A=a,
                B=B,
                As=sa,
                Bs=Bs,
                out_dtype=out_dtype,
                bias=bias,
                output_shape=shape,
            )

        if A.ndim != 2 or B.ndim != 2:
            return fallback()
        m, k = A.shape
        n = B.shape[1]
        tile = FP8.get((m, n, k))
        pad = (m, n, k) == (1771, 16384, 5120)
        use_lt = tuned is not None and (m, n, k) in tuned.MM
        if not (tile or pad or use_lt):
            return fallback()
        if not (
            bias is None
            and out_dtype == torch.bfloat16
            and A.is_cuda
            and A.dtype == B.dtype == torch.float8_e4m3fn
            and A.is_contiguous()
            and B.shape == (k, n)
            and B.stride() == (1, k)
            and As is not None
            and Bs is not None
            and A.device == B.device == As.device == Bs.device
            and As.dtype == Bs.dtype == torch.float32
            and As.is_contiguous()
            and Bs.is_contiguous()
            and As.shape == (m, 1)
            and Bs.shape == (n, 1)
            and tuple(output_shape) == (m, n)
        ):
            return fallback()
        if (m, n, k) == (1, 34816, 5120) and getattr(tuned, "INTEGRATED", False):
            from .tuned.fusions import gemv

            log("gemv-gateup 1")
            return gemv(A, B.T, As, Bs)
        if use_lt:
            result = tuned.matmul(A, B, As, Bs)
            if result is not None:
                log(f"lt {m}x{n}x{k}")
                return result
            if not (tile or pad):
                return fallback()
        if pad:
            if torch.cuda.is_current_stream_capturing():
                return fallback()
            log("qkvz-pad 1771")
            # Per-token scales allow a duplicate final row. Drop it after GEMM.
            return fallback(
                torch.cat((A, A[-1:])), torch.cat((As, As[-1:])), [m + 1, n]
            )[:m]
        cfg, parts = tile
        log(f"decode-fp8 {m}x{n}x{k} parts={parts}")
        args = A, B, As, Bs, out_dtype, bias
        return split(args, cfg, parts) if parts > 1 else triton_call(args, cfg)

    return apply_scaled_mm
