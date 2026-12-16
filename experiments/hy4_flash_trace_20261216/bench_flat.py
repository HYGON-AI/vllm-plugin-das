# SPDX-License-Identifier: Apache-2.0
"""Single-card comparison for flattening live receiver rows across 32 experts."""
import triton
import triton.language as tl
from hcu_vllm_das.moe.clamped_int8_triton import _value, _int8_rne


@triton.jit
def flat_no_y(X, Y, Q, Scales, Counts, ROWS: tl.constexpr, WORKERS: tl.constexpr):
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
