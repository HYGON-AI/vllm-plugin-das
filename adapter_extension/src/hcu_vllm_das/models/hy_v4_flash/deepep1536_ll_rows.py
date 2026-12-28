# SPDX-License-Identifier: Apache-2.0
"""Count-bounded BF16 activation and token INT8 quantization for latent experts."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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


def activate_quantize(gateup, activated, counts):
    experts, rows, width = gateup.shape
    # The kernel grid uses the actual number of local experts. Counts are
    # clamped per expert and row offsets are int64. Transport owns the budget.
    if (experts <= 0 or 512 % experts or rows <= 0 or width != 3072
            or activated.shape != (experts, rows, 1536) or counts.shape != (experts,)
            or gateup.dtype != torch.bfloat16 or activated.dtype != torch.bfloat16
            or counts.dtype != torch.int32 or gateup.device.type != 'cuda'
            or activated.device != gateup.device or counts.device != gateup.device
            or not all(value.is_contiguous() for value in (gateup, activated, counts))):
        raise ValueError('Flash LL activation requires contiguous native1536 expert storage')
    quantized = torch.empty_like(activated, dtype=torch.int8)
    scales = torch.empty((experts, rows, 1), dtype=torch.float32, device=activated.device)
    _activate[(experts, 16)](gateup, activated, counts, rows, 16, num_warps=2)
    _quantize[(experts, 16)](activated, quantized, scales, counts, rows, 16, num_warps=2)
    return quantized, scales
