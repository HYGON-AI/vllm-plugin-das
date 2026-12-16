# SPDX-License-Identifier: Apache-2.0
"""Isolated variant for bench_workers.py. The BF16 Y buffer stays untouched."""
import triton
import triton.language as tl
from hcu_vllm_das.moe.clamped_int8_triton import _value, _int8_rne


@triton.jit
def no_y(X, Y, Q, Scales, Counts,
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
        tl.store(Q + offset * 1536 + cols, _int8_rne(value, inverse), cols < 1536)
        tl.store(Scales + offset, tl.div_rn(maximum, 127.))
