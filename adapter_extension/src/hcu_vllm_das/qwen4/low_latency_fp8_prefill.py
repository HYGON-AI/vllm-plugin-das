# SPDX-License-Identifier: Apache-2.0
"""Prefill FP8 projections using the native kernel with eight warps."""

import os
from collections import Counter

import torch

from vllm.triton_utils import tl, triton
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
)


def prefill_fp8_mm(q, w, qs, ws):
    m, k = q.shape
    n = w.shape[1]
    if os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_CHANNELWISE', '0') == '1':
        from .low_latency_fp8_channelwise import try_mm as try_native_channelwise
        native = try_native_channelwise(q, w, qs, ws)
        if native is not None:
            return native
    if (
        os.getenv('HCU_QWEN4_FP8_PREFILL_TORCH_MM', '0') == '1'
        and 512 < m <= 16384
        and not torch.cuda.is_current_stream_capturing()
    ):
        # This container's hipBLASLt backend accepts row/channel scales but
        # cannot allocate its workspace during HIP Graph capture. Prefill is
        # eager; captured calls keep the existing Triton implementation.
        result = torch._scaled_mm(
            q, w, scale_a=qs.reshape(m, 1), scale_b=ws.reshape(1, n),
            out_dtype=torch.bfloat16, use_fast_accum=False,
        )
        _torch_calls[str((m, k, n))] += 1
        return result
    if (os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_TUNED', '0') == '1'
            and 1760 <= m <= 16384 and k == 2048 and n in (8192, 9216, 12288)):
        output = torch.empty((m, n), dtype=torch.bfloat16, device=q.device)
        # Opt-in ordering only: retain the native_tuned tile and arithmetic.
        group8 = (
            os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_GROUP8', '0') == '1'
            and m in (8192, 8195, 8397, 16384) and n in (9216, 12288)
            and q.dtype == w.dtype == torch.float8_e4m3fn
            and q.is_cuda and q.is_contiguous() and w.shape[0] == k
            and w.stride() == (1, k)
            and qs.dtype == ws.dtype == torch.float32
            and qs.shape == (m, 1) and ws.shape == (n, 1)
            and qs.is_contiguous() and ws.is_contiguous()
            and q.device == w.device == qs.device == ws.device
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938'
        )
        kernel = _grouped_scaled_mm_kernel if group8 else scaled_mm_kernel
        options = dict(GROUP_M=8) if group8 else {}
        kernel[(triton.cdiv(m, 128) * triton.cdiv(n, 256),)](
            q, w, qs, ws, output, None, m, n, k,
            q.stride(0), q.stride(1), w.stride(0), w.stride(1),
            output.stride(0), output.stride(1), tl.float32,
            BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
            BLOCK_SIZE_SCALE_A=128, BLOCK_SIZE_SCALE_B=256,
            USE_TD=False, B_T=True, num_warps=4, num_stages=1, **options,
        )
        _native_calls[str((m, k, n))] += 1
        return output
    output = torch.empty((m, n), dtype=torch.bfloat16, device=q.device)
    grouped = (
        os.getenv('HCU_QWEN4_FP8_PREFILL_GROUP_ORDER', '0') == '1'
        and 1760 <= m <= 8192 and k == 2048 and n in (8192, 9216, 12288)
        and q.dtype == w.dtype == torch.float8_e4m3fn
        and q.is_cuda and q.is_contiguous() and w.stride() == (1, k)
        and qs.dtype == ws.dtype == torch.float32
        and qs.numel() == m and ws.shape == (n, 1)
        and qs.is_contiguous() and ws.is_contiguous()
        and q.device == w.device == qs.device == ws.device
    )
    kernel = _grouped_scaled_mm_kernel if grouped else scaled_mm_kernel
    options = dict(GROUP_M=16) if grouped else {}
    if grouped:
        _grouped_calls[str((m, k, n))] += 1
    kernel[(triton.cdiv(m, 128) * triton.cdiv(n, 128),)](
        q, w, qs, ws, output, None,
        m, n, k, q.stride(0), q.stride(1),
        w.stride(0), w.stride(1), output.stride(0), output.stride(1),
        tl.float32,
        BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
        BLOCK_SIZE_SCALE_A=128, BLOCK_SIZE_SCALE_B=128,
        USE_TD=False, B_T=True, num_warps=8, num_stages=2, **options,
    )
    return output


_grouped_calls = Counter()
_torch_calls = Counter()
_native_calls = Counter()

@triton.jit
def _grouped_scaled_mm_kernel(a_ptr, b_ptr, scale_a_ptr, scale_b_ptr, c_ptr, bias_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, ACCUMULATOR_DTYPE: tl.constexpr, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, BLOCK_SIZE_SCALE_A: tl.constexpr, BLOCK_SIZE_SCALE_B: tl.constexpr, USE_TD: tl.constexpr=False, B_T: tl.constexpr=False, GROUP_M: tl.constexpr=1):
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    accumulator_dtype = ACCUMULATOR_DTYPE
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=accumulator_dtype)
    offsets_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    masks_am = offsets_am < M
    offsets_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    masks_bn = offsets_bn < N
    offsets_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    offsets_a = stride_am * offsets_am[:, None] + stride_ak * offsets_k[None, :]
    offsets_b = stride_bk * offsets_k[:, None] + stride_bn * offsets_bn[None, :]
    offsets_scale_am = tl.arange(0, BLOCK_SIZE_SCALE_A) + (BLOCK_SIZE_SCALE_A > 1) * pid_m * BLOCK_SIZE_M
    masks_scale_am = offsets_scale_am < M
    offsets_scale_bn = tl.arange(0, BLOCK_SIZE_SCALE_B) + (BLOCK_SIZE_SCALE_B > 1) * pid_n * BLOCK_SIZE_N
    masks_scale_bn = offsets_scale_bn < N
    a_ptrs = a_ptr + offsets_a
    b_ptrs = b_ptr + offsets_b
    scale_a_ptrs = scale_a_ptr + offsets_scale_am
    scale_b_ptrs = scale_b_ptr + offsets_scale_bn
    if USE_TD:
        a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[stride_am, 1], block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K])
        if B_T:
            b_desc = tl.make_tensor_descriptor(b_ptr, shape=[N, K], strides=[stride_bn, 1], block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K])
        else:
            b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[stride_bk, 1], block_shape=[BLOCK_SIZE_K, BLOCK_SIZE_N])
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if USE_TD:
            a = a_desc.load([pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K])
            if B_T:
                b = tl.trans(b_desc.load([pid_n * BLOCK_SIZE_N, k * BLOCK_SIZE_K]))
            else:
                b = b_desc.load([k * BLOCK_SIZE_K, pid_n * BLOCK_SIZE_N])
        else:
            masks_k = offsets_k < K
            masks_a = masks_am[:, None] & masks_k[None, :]
            a = tl.load(a_ptrs, mask=masks_a)
            masks_b = masks_k[:, None] & masks_bn[None, :]
            b = tl.load(b_ptrs, mask=masks_b)
        accumulator = tl.dot(a, b, accumulator, out_dtype=accumulator_dtype)
        offsets_k += BLOCK_SIZE_K
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    masks_scale_a = masks_scale_am[:, None] & (tl.arange(0, 1) < 1)[:, None]
    scale_a = tl.load(scale_a_ptrs[:, None], masks_scale_a)
    scale_a = scale_a.broadcast_to((BLOCK_SIZE_M, 1))
    accumulator = scale_a * accumulator.to(tl.float32)
    masks_scale_b = masks_scale_bn[:, None] & (tl.arange(0, 1) < 1)[None, :]
    scale_b = tl.load(scale_b_ptrs[:, None], masks_scale_b)
    scale_b = scale_b.broadcast_to((BLOCK_SIZE_N, 1))
    accumulator = scale_b.T * accumulator.to(tl.float32)
    if bias_ptr:
        offsets_bias = offsets_bn
        bias_ptrs = bias_ptr + offsets_bias
        bias_mask = offsets_bias < N
        bias = tl.load(bias_ptrs, bias_mask)
        accumulator += bias
    c = accumulator.to(c_ptr.type.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_cm = offs_cm.to(tl.int64)
    offs_cn = offs_cn.to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)

def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_GROUP_ORDER', '0')=='1',
                calls=dict(_grouped_calls), group_m=16, native_int64_addressing=True,
                supported_rows=[1760,8192],supported_kn=[[2048,8192],[2048,9216],[2048,12288]],
                native_decode=True,persistent_request_cache_bytes=0,
                torch_enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_TORCH_MM', '0')=='1',
                torch_calls=dict(_torch_calls),torch_graph_fallback=True,
                native_tuned_enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_TUNED','0')=='1',
                native_tuned_calls=dict(_native_calls),native_tuned_tile=[128,256,128,4,1])
