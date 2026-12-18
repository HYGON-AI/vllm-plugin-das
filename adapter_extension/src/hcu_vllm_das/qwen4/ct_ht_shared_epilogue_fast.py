"""TP1 BF16 gated shared and routed sum. Do not move the native sigmoid,
remove BF16 rounding between multiply and add, or read a pending EP handle.
Evaluation only; no model hooks or other side effects on import.
"""
import torch,triton
from triton import language as tl

@triton.jit
def _scale_plus(S,G,R,Y,BS:tl.constexpr):
    pid=tl.program_id(0)
    i=pid*BS+tl.arange(0,BS)
    gate=tl.load(G+pid//(2048//BS)).to(tl.float32)
    shared=tl.load(S+i).to(tl.float32)
    routed=tl.load(R+i).to(tl.float32)
    scaled=(shared*gate).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+i,scaled+routed)


_instances={}
def merge(shared,gate,routed,bs=1024,warps=2):
    n=shared.shape[0]
    if not (bs in (1024,2048) and warps in (2,4) and 512<=n<=8192
            and shared.shape==routed.shape==(n,2048) and gate.shape==(n,1)
            and gate.device==shared.device==routed.device and gate.is_cuda
            and shared.dtype==routed.dtype==gate.dtype==torch.bfloat16
            and shared.is_contiguous() and routed.is_contiguous() and gate.is_contiguous()):
        return gate*shared+routed
    if (shared.data_ptr()|gate.data_ptr()|routed.data_ptr())&15:
        return gate*shared+routed
    y=torch.empty_like(shared);grid=(n*(2048//bs),1,1)
    key=(shared.device.index,bs,warps);fn=_instances.get(key)
    if fn is None:
        # Let the normal launcher resolve the owner's options/ABI first. Only
        # retain executable code, never the stream, input tensors or grid.
        fn=_scale_plus[grid](shared,gate,routed,y,bs,num_warps=warps,num_stages=1,enable_fp_fusion=False)
        _instances[key]=fn
    else:
        fn[grid](shared,gate,routed,y,bs)
    return y
