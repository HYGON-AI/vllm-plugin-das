# SPDX-License-Identifier: Apache-2.0
"""Opt-in native channelwise FP8 GEMM for qualified Qwen4 QKV layouts.

Non-exact candidate: enable only after the full-model numerical/accuracy gate.
The checkpoint FP8 bytes and per-token/per-channel FP32 scales are unchanged.
"""
import os
from collections import Counter

import torch

_calls = Counter()


def try_mm(q, w, qs, ws):
    if os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_CHANNELWISE', '0') != '1':
        return None
    m, k = q.shape
    n = w.shape[1]
    if not (
        m in (8192, 8195, 8397, 16384) and k == 2048 and n in (9216, 12288)
        and q.dtype == w.dtype == torch.float8_e4m3fn
        and q.is_cuda and q.is_contiguous() and w.shape[0] == k
        and w.stride() == (1, k)
        and qs.dtype == ws.dtype == torch.float32
        and qs.shape == (m, 1) and ws.shape == (n, 1)
        and qs.is_contiguous() and ws.is_contiguous()
        and q.device == w.device == qs.device == ws.device
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938'
    ):
        return None
    from lightop._lmslim_native.quantize.quant_ops import hipblaslt_w8a8_channelwise_gemm
    ok, out = hipblaslt_w8a8_channelwise_gemm(
        q, w.T, qs, ws, m, n, k, 'NT', torch.bfloat16, None)
    if not ok:
        raise RuntimeError('native channelwise FP8 GEMM returned failure')
    _calls[str((m, k, n))] += 1
    return out.reshape(m, n).contiguous()


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_CHANNELWISE', '0') == '1',
                calls=dict(_calls), exact=False, weight_prepack_bytes=0,
                backend='lightop native hipBLASLt channelwise')


_shared_calls = Counter()


def try_shared_mm(q, w, qs, ws):
    """Qualified shared-expert shapes only; FP32 scales remain unchanged.

    Native accumulation is not bitwise identical. Default off until the model
    numerical/accuracy gate; no prepack or persistent activation/weight cache.
    """
    if os.getenv('HCU_QWEN4_FP8_PREFILL_SHARED_CHANNELWISE', '0') != '1':
        return None
    m, k = q.shape
    n = w.shape[1]
    if not (
        m in (8192, 8397, 16384)
        and (k, n) in ((2048, 1024), (512, 2048))
        and q.dtype == w.dtype == torch.float8_e4m3fn
        and q.is_cuda and q.is_contiguous() and w.shape[0] == k
        and w.stride() == (1, k)
        and qs.dtype == ws.dtype == torch.float32
        and qs.shape == (m, 1) and ws.shape == (n, 1)
        and qs.is_contiguous() and ws.is_contiguous()
        and q.device == w.device == qs.device == ws.device
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(':', 1)[0] == 'gfx938'
    ):
        return None
    from lightop._lmslim_native.quantize.quant_ops import hipblaslt_w8a8_channelwise_gemm
    ok, out = hipblaslt_w8a8_channelwise_gemm(
        q, w.T, qs, ws, m, n, k, 'NT', torch.bfloat16, None)
    if not ok:
        raise RuntimeError('native shared channelwise FP8 GEMM returned failure')
    _shared_calls[str((m, k, n))] += 1
    return out.reshape(m, n).contiguous()


def audit_shared():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_SHARED_CHANNELWISE', '0') == '1',
                calls=dict(_shared_calls), exact=False, weight_prepack_bytes=0,
                qualified_rows=[8192, 8397, 16384],
                qualified_kn=[[2048, 1024], [512, 2048]],
                backend='lightop native hipBLASLt channelwise')
