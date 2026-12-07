# SPDX-License-Identifier: Apache-2.0
"""Static private-MTP vocabulary intervals, packed once after weight loading.

Included logits retain the existing INT8 arithmetic. Other proposal logits are
-inf. This changes the private draft distribution; the target is independent.
"""
import torch
import triton
import triton.language as tl


def validate_ranges(ranges):
    ranges = tuple((int(a), int(b)) for a, b in ranges)
    if not ranges or len(ranges) > 4:
        raise ValueError('Expected one to four static draft vocabulary intervals')
    last = 0
    for a, b in ranges:
        if not (last <= a < b <= 248320 and a % 4 == b % 4 == 0):
            raise ValueError('Draft intervals must be ordered, disjoint and aligned to four')
        last = b
    if sum(b-a for a, b in ranges) < 32768:
        raise ValueError('Compact draft vocabulary must retain at least 32768 entries')
    return ranges


def pack(weight, scales, ranges):
    ranges = validate_ranges(ranges)
    if not (weight.shape == (2048,248320) and weight.dtype == torch.int8
            and weight.stride() == (1,2048) and scales.shape == (248320,1)
            and scales.dtype == torch.float32 and scales.is_contiguous()
            and weight.is_cuda and weight.device == scales.device):
        raise ValueError('Unsupported source private INT8 vocabulary weights')
    q = torch.cat([weight[:,a:b].t() for a,b in ranges], dim=0).contiguous().t()
    s = torch.cat([scales[a:b] for a,b in ranges], dim=0).contiguous()
    return q,s


@triton.jit
def draft_compact_expand(SHORT, OUT, RANGES:tl.constexpr, B:tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0,B)
    value = tl.full((B,), -float('inf'), tl.float32)
    base = 0
    for j in tl.static_range(len(RANGES)):
        lo = RANGES[j][0]
        hi = RANGES[j][1]
        keep = (i >= lo) & (i < hi)
        v = tl.load(SHORT + base + i-lo, keep, 0).to(tl.float32)
        value = tl.where(keep, v, value)
        base += hi-lo
    tl.store(OUT+i, value, i<248320)


def project(x, weight, scales, *, ranges):
    from .low_latency_int8_head_candidate import project as int8_project
    ranges = validate_ranges(ranges)
    count = sum(b-a for a,b in ranges)
    if not (x.shape == (1,2048) and weight.shape == (2048,count)
            and scales.shape == (count,1)):
        raise ValueError('Unsupported compact private draft shape')
    short = int8_project(x,weight,scales,kind='packed',bn=4,warps=2)
    result=x.new_empty((1,248320))
    draft_compact_expand[(triton.cdiv(248320,1024),)](
        short,result,ranges,1024,num_warps=4)
    return result
