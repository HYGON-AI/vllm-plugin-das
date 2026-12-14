# SPDX-License-Identifier: Apache-2.0
"""Opt-in dense prefill quantization with native per-token FP8 rounding."""
import os

import torch
import triton

from .low_latency_fp8_prefill_pointwise import _quant

_selected_rows = {}


def try_quant(x):
    if not (
        os.getenv('HCU_QWEN4_FP8_PREFILL_DENSE_QUANT', '0') == '1'
        and x.ndim == 2 and 512 < x.shape[0] <= 8192
        and x.shape[1] in (512, 2048, 4096)
        and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    ):
        return None
    m, k = x.shape
    rows = 4 if k == 512 or (k == 2048 and m >= 2048) else (2 if k == 4096 and m >= 2048 else 1)
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _quant[(triton.cdiv(m, rows),)](
        x, q, scale, x.stride(0), m, k, k, rows, True, 0,
        num_warps=4, num_stages=1,
    )
    key = f'{k}:{m}'
    _selected_rows[key] = _selected_rows.get(key, 0) + 1
    return q, scale


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_DENSE_QUANT', '0') == '1',
                calls=dict(_selected_rows), supported_rows=[513, 8192],
                widths=[512, 2048, 4096], decode_unchanged=True,
                persistent_request_cache_bytes=0,
                rounding='Native FP32 RN scale and reciprocal; per-token FP8 E4M3 clamp')
