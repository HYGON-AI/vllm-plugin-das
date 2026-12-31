# Private HY4 MLP output only. Preserve the BF16 add and normalization boundaries.
import torch,triton
import triton.language as tl
@triton.jit
def sum_rms_108(A,B,W,Y,eps):
    i=tl.program_id(0)
    j=tl.arange(0,4096)
    mask=j<3072
    v=tl.load(A+3072*i+j,mask,0.).to(tl.float32)
    r=tl.load(B+3072*i+j,mask,0.).to(tl.float32)
    weight=tl.load(W+j,mask,0.).to(tl.float32)
    x=(v+r).to(tl.bfloat16).to(tl.float32)
    mean=tl.sum(x*x,0)*(1./3072.)
    norm=(x*tl.rsqrt(mean+eps)).to(tl.bfloat16)
    tl.store(Y+3072*i+j,norm.to(tl.float32)*weight,mask)
def apply(a,b,w,eps):
    n=a.shape[0]
    assert a.shape==b.shape==(n,3072) and w.shape==(3072,)
    assert a.dtype==b.dtype==w.dtype==torch.bfloat16 and a.device==b.device==w.device
    assert a.is_contiguous() and b.is_contiguous() and w.is_contiguous()
    y=torch.empty_like(a)
    if n:sum_rms_108[(n,)](a,b,w,y,eps,num_warps=4,enable_fp_fusion=False)
    return y


_seen=set()
@torch.library.custom_op("hy41_dp8::sum_rms108",mutates_args=(),device_types="cuda")
def fused(a:torch.Tensor,b:torch.Tensor,w:torch.Tensor,eps:float)->torch.Tensor:
    from vllm.model_executor.layers.hy41_fast import rms_hy41
    if (a.shape==(48,3072) and a.is_contiguous() and b.is_contiguous() and w.is_contiguous()
            and a.dtype==b.dtype==w.dtype==torch.bfloat16 and a.device==b.device==w.device):
        out=apply(a,b,w,eps)
        if torch.cuda.is_current_stream_capturing() and w.data_ptr() not in _seen:
            _seen.add(w.data_ptr())
            print('D149_SUM_RMS_M48',len(_seen),flush=True)
        return out
    return rms_hy41(a+b,w,eps)
@fused.register_fake
def _(a,b,w,eps):return torch.empty_like(a,memory_format=torch.contiguous_format)
