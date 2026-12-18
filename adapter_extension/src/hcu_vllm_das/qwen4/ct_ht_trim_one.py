"""One specialization for the original int32 local expert mask and count.
For the measured bounds only. This module does not touch AITER or DeepEP.
"""
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['capacity','BM'],do_not_specialize_on_alignment=['capacity','BM'])
def _trim_runtime(ExpertIds,Count,capacity,BM):
    blocks = tl.arange(0, 8192)
    size = tl.load(Count)
    live = (blocks < capacity) & (blocks * BM < size)
    e = tl.load(ExpertIds + blocks, live, other=256)
    local = live & (e >= 0) & (e < 128)
    tl.store(ExpertIds + blocks, tl.where(local, e, 0), blocks < capacity)
    tl.store(Count, tl.sum(local.to(tl.int32), 0) * BM)

def trim(experts,count,bm):
    import torch
    cap=experts.numel()
    if (not 0<cap<=8192 or bm not in (16,32,64,128) or not experts.is_cuda
        or experts.device!=count.device or experts.dtype!=torch.int32 or count.dtype!=torch.int32
        or count.shape!=(1,) or experts.ndim!=1 or not experts.is_contiguous() or not count.is_contiguous()):
        return False
    _trim_runtime[(1,)](experts,count,cap,bm,num_warps=4)
    return True
