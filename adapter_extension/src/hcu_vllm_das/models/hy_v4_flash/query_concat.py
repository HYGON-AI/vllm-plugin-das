# SPDX-License-Identifier: Apache-2.0
"""Copy strided BF16 decode queries directly into the Core workspace."""
import triton
import triton.language as tl


@triton.jit
def _concat(X, Z, Out, sx0, sx1, sz0, sz1, HEADS: tl.constexpr):
    i = tl.program_id(0)
    r, h = i // HEADS, i % HEADS
    r, h = r.to(tl.int64), h.to(tl.int64)
    a = tl.arange(0, 512)
    b = tl.arange(0, 64)
    x = tl.load(X + r * sx0 + h * sx1 + a)
    z = tl.load(Z + r * sz0 + h * sz1 + b)
    tl.store(Out + i * 576 + a, x)
    tl.store(Out + i * 576 + 512 + b, z)


def concat_query(nope, rope, output):
    rows, heads = nope.shape[:2]
    _concat[(rows * heads,)](
        nope, rope, output, *nope.stride()[:2], *rope.stride()[:2],
        HEADS=heads, num_warps=1,
    )
