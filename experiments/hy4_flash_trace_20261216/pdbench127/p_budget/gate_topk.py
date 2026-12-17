"""Isolated P16 routing candidate. Does not patch torch, vLLM or the adapter."""
import triton
import triton.language as tl


@triton.jit
def _p_gate_ids(Selection, Ids):
    # Selection is the unchanged FP32 sigmoid + correction bias.
    # Return only IDs. The caller still gathers uncorrected weights and
    # normalizes using the original implementation.
    row = tl.program_id(0)
    expert = tl.arange(0, 512)
    values = tl.load(Selection + 512 * row + expert)
    bits = values.to(tl.int32, bitcast=True)
    # Monotone signed integer keys. Keep -0 below +0. Treat NaNs as largest.
    key = tl.where(bits < 0, bits ^ 0x7fffffff, bits)
    key = tl.where(values != values, 0x7fffffff, key)
    pivot = tl.min(tl.topk(key, 16, dim=0), axis=0)
    above = key > pivot
    tie = key == pivot
    # Pack two independent prefix sums into one scan. Both fit in 10 bits.
    counts = tl.cumsum(above.to(tl.int32) + (tie.to(tl.int32) << 10), axis=0)
    n = tl.sum(above.to(tl.int32), axis=0)
    slot = tl.where(above, counts & 1023, n + (counts >> 10)) - 1
    keep = above | (tie & (slot < 16))
    tl.store(Ids + 16 * row + tl.where(keep, slot, 0), expert, mask=keep)


def select_ids(scores, warps):
    import torch
    if (scores.ndim != 2 or scores.shape[1] != 512 or not scores.is_contiguous()
            or scores.dtype != torch.float32 or warps not in (1,2,4,8)):
        raise ValueError('only contiguous FP32 [N,512] and reviewed warp counts')
    result = scores.new_empty((scores.shape[0],16),dtype=torch.int64)
    if scores.shape[0]:
        _p_gate_ids[(scores.shape[0],)](scores, result, num_warps=warps, num_stages=1)
    return result
