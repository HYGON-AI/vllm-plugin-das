# SPDX-License-Identifier: Apache-2.0
"""Bounded FP8 dense GEMM policy using the installed native arithmetic."""
import os
from collections import Counter

import torch
from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import scaled_mm_kernel

_calls = Counter()
_shapes = ((2048, 12288), (2048, 9216), (2048, 8192),
           (2048, 4096), (2048, 1024), (512, 2048))


@triton.jit
def _medium_fp8_kernel(Q, W, QS, WS, Y, M, N, K, SQ, SW,
                       BM: tl.constexpr):
    # Inline the native kernel, retaining its int64 addressing, K order,
    # FP32 accumulation and per-token/per-channel scale multiplication.
    scaled_mm_kernel(
        Q, W, QS, WS, Y, None, M, N, K, SQ, 1, 1, SW, N, 1,
        tl.float32, BLOCK_SIZE_M=BM, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
        BLOCK_SIZE_SCALE_A=BM, BLOCK_SIZE_SCALE_B=128,
        USE_TD=False, B_T=True,
    )


def try_mm(q, w, qs, ws, dtype, bias):
    if os.getenv('HCU_QWEN4_FP8_MEDIUM_GEMM', '0') != '1':
        return None
    if not all(isinstance(t, torch.Tensor) for t in (q, w, qs, ws)):
        return None
    if q.ndim != 2 or w.ndim != 2:
        return None
    m, k = q.shape
    n = w.shape[1]
    if not (
        65 <= m <= 512 and (k, n) in _shapes
        and q.dtype == w.dtype == torch.float8_e4m3fn
        and dtype == torch.bfloat16 and bias is None
        and q.is_cuda and q.is_contiguous() and w.shape[0] == k
        and w.stride() == (1, k)
        and qs.dtype == ws.dtype == torch.float32
        and qs.numel() == m and ws.shape == (n, 1)
        and qs.is_contiguous() and ws.is_contiguous()
        and q.device == w.device == qs.device == ws.device
    ):
        return None
    out = torch.empty((m, n), dtype=dtype, device=q.device)
    bm = 64 if m <= 128 else 128
    _medium_fp8_kernel[(triton.cdiv(m, bm)*triton.cdiv(n, 128),)](
        q, w, qs, ws, out, m, n, k, q.stride(0), w.stride(1), bm,
        num_warps=8, num_stages=2,
    )
    _calls[str((m, k, n))] += 1
    return out


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_MEDIUM_GEMM', '0') == '1',
                calls=dict(_calls), rows=[65, 512], kn_shapes=list(_shapes),
                policy=dict(block_m='64 through 128 rows; otherwise 128',
                            block_n=128, block_k=128, num_warps=8, num_stages=2),
                native_kernel_body=True, extra_persistent_gpu_bytes=0)
