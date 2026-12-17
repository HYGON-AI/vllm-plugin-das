# SPDX-License-Identifier: Apache-2.0
"""Persistent HY4 masked activation with the native two BF16 boundaries."""
import torch
from vllm.triton_utils import tl, triton

from .clamped_int8_triton import _int8_rne, _value


@triton.jit
def _quantize(X, Q, S, COUNTS, T: tl.constexpr, COUNT_STRIDE: tl.constexpr,
              PARALLEL: tl.constexpr = 128):
    expert = tl.program_id(0)
    row = tl.program_id(1)
    end = tl.load(COUNTS + expert * COUNT_STRIDE)
    cols = tl.arange(0, 2048)
    # The input spans more than 2**31 elements when T > 32768.
    base = expert.to(tl.int64) * T
    while row < end:
        index = base + row
        offset = index * 4096
        value = _value(tl.load(X + offset + cols),
                       tl.load(X + offset + 2048 + cols))
        amax = tl.maximum(tl.max(tl.abs(value), 0), 1.e-10)
        scale = tl.div_rn(amax, 127.)
        inverse = tl.div_rn(127., amax)
        tl.store(Q + index * 2048 + cols, _int8_rne(value, inverse))
        tl.store(S + index, scale)
        row += PARALLEL


def quantize(value, counts, *, limit):
    """Counts are GPU-owned; callers guarantee each count lies in [0, T]."""
    if (value.ndim != 3 or value.shape[0] != 16 or value.shape[2] != 4096
            or value.dtype != torch.bfloat16 or not value.is_cuda
            or not value.is_contiguous() or limit != 10.):
        raise ValueError('HY4 native activation requires HIP BF16 [16,T,4096], clamp10')
    if (counts.shape != (16,) or counts.dtype != torch.int32
            or counts.device != value.device):
        raise ValueError('HY4 native activation requires 16 device INT32 counts')
    experts, capacity, _ = value.shape
    output = torch.empty((experts, capacity, 2048), device=value.device, dtype=torch.int8)
    scale = torch.empty((experts, capacity, 1), device=value.device, dtype=torch.float32)
    if capacity:
        _quantize[(experts, 128)](value, output, scale, counts, capacity, counts.stride(0),
                                 num_warps=4, enable_fp_fusion=False)
    return output, scale
