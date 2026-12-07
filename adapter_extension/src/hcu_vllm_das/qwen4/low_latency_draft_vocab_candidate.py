# SPDX-License-Identifier: Apache-2.0
"""Private learned-MTP proposal vocabulary prefix; target head is independent.

This deliberately changes draft proposals. Excluded vocabulary logits are -inf.
Included logits preserve the existing INT8 arithmetic. It is not an exact
replacement of the original full-vocabulary proposal distribution.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def draft_vocab_expand(SHORT, OUT, N: tl.constexpr, FULL: tl.constexpr,
                      B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(SHORT + i, i < N, 0)
    tl.store(OUT + i, tl.where(i < N, value, -float('inf')), i < FULL)


def project(x, weight, scales, *, limit=131072):
    from .low_latency_int8_head_candidate import project as int8_project
    if not (x.shape == (1, 2048) and x.dtype == torch.bfloat16
            and weight.shape == (2048, 248320) and scales.shape == (248320, 1)
            and limit in (65536, 131072, 196608)):
        raise ValueError('Unsupported private draft vocabulary prefix')
    short = int8_project(x, weight[:, :limit], scales[:limit],
                         kind='packed', bn=4, warps=2)
    result = x.new_empty((1, 248320))
    draft_vocab_expand[(triton.cdiv(248320, 1024),)](
        short, result, limit, 248320, 1024, num_warps=4)
    return result
