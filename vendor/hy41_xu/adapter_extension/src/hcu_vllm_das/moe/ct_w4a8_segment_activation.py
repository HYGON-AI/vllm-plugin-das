# SPDX-License-Identifier: Apache-2.0
"""Quantize the live prefix of each fixed-HT HIPC expert segment."""
from functools import lru_cache

import torch
from vllm.triton_utils import triton, tl

from .clamped_int8_triton import _value, _int8_rne


@triton.jit
def _quantize_segments(x, output, scales, counts, ends, workers: tl.constexpr):
    expert = tl.program_id(0)
    count = tl.load(counts + expert)
    start = tl.load(ends + expert) - count
    c = tl.arange(0, 2048)
    t = 2048 + tl.arange(0, 256)
    for offset in range(tl.program_id(1), count, workers):
        row = (start + offset).to(tl.int64)
        gate = x + row * 4608
        dest = output + row * 2304
        a = _value(tl.load(gate + c), tl.load(gate + 2304 + c))
        b = _value(tl.load(gate + t), tl.load(gate + 2304 + t))
        peak = tl.maximum(tl.maximum(tl.max(tl.abs(a), 0), tl.max(tl.abs(b), 0)), 1.e-10)
        scale = tl.div_rn(peak, 127.)
        inverse = tl.div_rn(127., peak)
        tl.store(dest + c, _int8_rne(a, inverse))
        tl.store(dest + t, _int8_rne(b, inverse))
        tl.store(scales + row, scale)


def quantize_segments(x, output, counts, ends):
    scales = x.new_empty((x.shape[0], 1), dtype=torch.float32)
    workers = 128
    _quantize_segments[(counts.numel(), workers)](
        x, output, scales, counts, ends, workers, num_warps=4, enable_fp_fusion=False)
    return output, scales


@lru_cache(maxsize=8)
def matches_provider(native, device):
    sizes = [0, 1, 64, 129, 257]
    offset = 0
    ends, live = [], []
    for count in sizes:
        ends.append(offset + count)
        live.extend(range(offset, offset + count))
        offset += (count + 127) // 128 * 128
    generator = torch.Generator(device=device).manual_seed(107)
    x = (torch.randn(offset, 4608, device=device, generator=generator) * 8).bfloat16()
    x[0].zero_()
    expected = native(x, limit=10.)
    output = torch.empty((offset, 2304), device=device, dtype=torch.int8)
    actual = quantize_segments(x, output, torch.tensor(sizes, device=device, dtype=torch.int32),
                               torch.tensor(ends, device=device, dtype=torch.int32))
    rows = torch.tensor(live, device=device)
    return all(torch.equal(a[rows], b[rows]) for a, b in zip(actual, expected, strict=True))
