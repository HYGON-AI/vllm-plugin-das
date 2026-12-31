# SPDX-License-Identifier: Apache-2.0
"""Pure-prompt E5M2 packing for large cache spans and AOT cache misses."""

import triton
import triton.language as tl


@triton.jit
def pack_prompt(K, V, LENGTH, TAB, CU, KBUF, VBUF, CK, CQ,
                LEAD, B, KP: tl.constexpr, VP: tl.constexpr,
                KH: tl.constexpr, VH: tl.constexpr, KT: tl.constexpr,
                VT: tl.constexpr, TS: tl.constexpr, ROWS: tl.constexpr,
                SCAN: tl.constexpr, DST_STRIDE: tl.constexpr = 512):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.program_id(2)
    # Prefix sums use live lengths, never the scheduler's capacity bounds.
    prev = tl.arange(0, SCAN)
    start = tl.sum(tl.load(LENGTH + prev, mask=prev < seq, other=0), 0)
    length = tl.load(LENGTH + seq)
    if (tile == 0) & (head == 0):
        tl.store(CK + seq, start)
        tl.store(CQ + seq, tl.load(CU + seq))
        if seq == B - 1:
            tl.store(CK + B, start + length)
            tl.store(CQ + B, tl.load(CU + B))
    if tile * ROWS >= length:
        return
    # ROWS divides the 64-token physical page. Widen before multiplying
    # the page number by the interleaved K/V stride.
    page = tl.load(TAB + seq * TS + tile * ROWS // 64).to(tl.int64)
    row = tile * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 256)
    mask = row[:, None] < length
    dst = (start + row[:, None]) * DST_STRIDE + head * 256 + col[None, :]
    k = tl.load(K + page * KP + head * KH + (row[:, None] % 64) * KT
                + col[None, :], mask=mask, other=0)
    v = tl.load(V + page * VP + head * VH + (row[:, None] % 64) * VT
                + col[None, :], mask=mask, other=0)
    tl.store(KBUF + dst, k.to(tl.float8e5, bitcast=True).to(tl.float32), mask=mask)
    tl.store(VBUF + dst, v.to(tl.float8e5, bitcast=True).to(tl.float32), mask=mask)
