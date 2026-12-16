# SPDX-License-Identifier: Apache-2.0
"""Count-bounded BF16 activation and token INT8 quantization for latent experts."""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ...moe.clamped_int8_triton import _int8_rne, _value


@triton.jit
def _activate_quantize_native(X, Y, Q, Scales, Counts,
                              ROWS: tl.constexpr, WORKERS: tl.constexpr):
    expert, worker = tl.program_id(0), tl.program_id(1)
    count = tl.minimum(tl.maximum(tl.load(Counts + expert), 0), ROWS)
    cols = tl.arange(0, 2048)
    for row in range(worker, count, WORKERS):
        offset = expert.to(tl.int64) * ROWS + row
        gate = tl.load(X + offset * 3072 + cols, cols < 1536, 0)
        up = tl.load(X + offset * 3072 + 1536 + cols, cols < 1536, 0)
        # Reuse the native arithmetic used by the qualified standard HY4
        # optimization: BF16 SiLU, BF16 product, signed RNE quantization.
        value = _value(gate, up)
        maximum = tl.maximum(tl.max(tl.abs(value)), 1.e-10)
        inverse = tl.div_rn(127., maximum)
        tl.store(Y + offset * 1536 + cols, value, cols < 1536)
        tl.store(Q + offset * 1536 + cols, _int8_rne(value, inverse), cols < 1536)
        tl.store(Scales + offset, tl.div_rn(maximum, 127.))


@triton.jit
def _activate_quantize_flat(X, Y, Q, Scales, Counts, ROWS: tl.constexpr, WORKERS: tl.constexpr):
    # Grid (32, WORKERS). The flat assignment has no expert-specific loops.
    pid = tl.program_id(1) * 32 + tl.program_id(0)
    local = tl.arange(0, 32)
    counts = tl.minimum(tl.maximum(tl.load(Counts + local), 0), ROWS)
    ends = tl.cumsum(counts, axis=0)
    total = tl.max(ends, 0)
    cols = tl.arange(0, 2048)
    for idx in range(pid, total, 32 * WORKERS):
        before = ends <= idx
        expert = tl.sum(before.to(tl.int32), 0)
        start = tl.max(tl.where(before, ends, 0), 0)
        offset = expert * ROWS + (idx - start)
        gate = tl.load(X + offset * 3072 + cols, cols < 1536, 0)
        up = tl.load(X + offset * 3072 + 1536 + cols, cols < 1536, 0)
        value = _value(gate, up)
        maximum = tl.maximum(tl.max(tl.abs(value)), 1.e-10)
        inverse = tl.div_rn(127., maximum)
        tl.store(Q + offset * 1536 + cols, _int8_rne(value, inverse), cols < 1536)
        tl.store(Scales + offset, tl.div_rn(maximum, 127.))


@triton.jit
def _activate(X, Y, Counts, ROWS: tl.constexpr, WORKERS: tl.constexpr):
    expert, worker = tl.program_id(0), tl.program_id(1)
    count = tl.minimum(tl.maximum(tl.load(Counts + expert), 0), ROWS)
    cols = tl.arange(0, 2048)
    for row in range(worker, count, WORKERS):
        offset = expert.to(tl.int64) * ROWS + row
        gate = tl.load(X + offset * 3072 + cols, cols < 1536, 0).to(tl.float32)
        up = tl.load(X + offset * 3072 + 1536 + cols, cols < 1536, 0).to(tl.float32)
        gate = tl.minimum(gate, 10.)
        up = tl.minimum(tl.maximum(up, -10.), 10.)
        value = gate * (1. / (1. + tl.exp(-gate))) * up
        tl.store(Y + offset * 1536 + cols, value.to(tl.bfloat16), cols < 1536)


@triton.jit
def _quantize(X, Q, Scales, Counts, ROWS: tl.constexpr, WORKERS: tl.constexpr):
    expert, worker = tl.program_id(0), tl.program_id(1)
    count = tl.minimum(tl.maximum(tl.load(Counts + expert), 0), ROWS)
    cols = tl.arange(0, 2048)
    for row in range(worker, count, WORKERS):
        offset = expert.to(tl.int64) * ROWS + row
        value = tl.load(X + offset * 1536 + cols, cols < 1536, 0).to(tl.float32)
        maximum = tl.maximum(tl.max(tl.abs(value)), 1e-10)
        quantized = libdevice.nearbyint(value * (127. / maximum)).to(tl.int8)
        tl.store(Q + offset * 1536 + cols, quantized, cols < 1536)
        tl.store(Scales + offset, maximum / 127.)


def activate_quantize(gateup, activated, counts, *, scratch_only=False):
    """When scratch_only is true, callers must only consume the returned Q and scales."""
    experts, rows, width = gateup.shape
    if (experts not in (32, 64, 128) or rows not in (256, 512, 1024, 1536, 2048, 3072) or width != 3072
            or activated.shape != (experts, rows, 1536) or counts.shape != (experts,)
            or gateup.dtype != torch.bfloat16 or activated.dtype != torch.bfloat16
            or counts.dtype != torch.int32 or gateup.device.type != 'cuda'
            or activated.device != gateup.device or counts.device != gateup.device
            or not all(value.is_contiguous() for value in (gateup, activated, counts))):
        raise ValueError('Flash LL activation requires contiguous native1536 EP4/EP8 storage')
    quantized = torch.empty_like(activated, dtype=torch.int8)
    scales = torch.empty((experts, rows, 1), dtype=torch.float32, device=activated.device)
    if os.environ.get('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS') == '1':
        workers = int(os.environ.get('HCU_HY4_FLASH_LL_ACTIVATION_WORKERS', '128'))
        if workers not in (16, 32, 64, 128):
            raise ValueError('Flash native activation workers must be 16, 32, 64 or 128')
        if (scratch_only and experts == 32 and rows == 2048
                and os.environ.get('HCU_HY4_FLASH_LL_FLAT_ACTIVATION') == '1'):
            # D16 native1536 only. Recompute live offsets from device counts
            # in every graph replay, without changing the expert assignment.
            _activate_quantize_flat[(32, 32)](
                gateup, activated, quantized, scales, counts, rows, 32,
                num_warps=2, enable_fp_fusion=False)
            return quantized, scales
        _activate_quantize_native[(experts, workers)](
            gateup, activated, quantized, scales, counts, rows, workers,
            num_warps=4, enable_fp_fusion=False)
        return quantized, scales
    _activate[(experts, 16)](gateup, activated, counts, rows, 16, num_warps=2)
    _quantize[(experts, 16)](activated, quantized, scales, counts, rows, 16, num_warps=2)
    return quantized, scales
