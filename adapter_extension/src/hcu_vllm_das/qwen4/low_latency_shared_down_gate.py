# SPDX-License-Identifier: Apache-2.0
"""Small-M shared INT8 down projection and BF16 expert gate fusion."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from .low_latency_int8_packed import _dot4

@triton.jit
def shared_down_gate(Q,QS,W,WS,X,G,Y,M:tl.constexpr,SX:tl.constexpr,BN:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,128)
    w=tl.load(W+n[:,None]*128+k[None,:])
    ws=tl.load(WS+n)
    h=tl.arange(0,2048)
    gw=tl.load(G+h).to(tl.float32)
    for m in tl.static_range(M):
        q=tl.load(Q+m*128+k)
        acc=tl.sum(_dot4(w,q[None,:]),axis=1).to(tl.float32)
        sx=tl.load(QS+m)
        down=((acc*sx)*ws).to(tl.bfloat16).to(tl.float32)
        x=tl.load(X+m*SX+h).to(tl.float32)
        gate=tl.sum(x*gw,0).to(tl.bfloat16).to(tl.float32)
        gate=(1.0/(1.0+libdevice.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        tl.store(Y+m*2048+n,down*gate)

def shared_down_gate_mm(q,qs,w,ws,x,gate,*,bn=8,warps=4):
    m=q.shape[0]
    if not (1<=m<=4 and q.shape==(m,512) and w.shape==(512,2048)
            and w.stride()==(1,512) and q.dtype==w.dtype==torch.int8
            and x.shape==(m,2048) and gate.shape==(1,2048)
            and x.dtype==gate.dtype==torch.bfloat16 and x.stride(1)==1
            and qs.shape==(m,1) and ws.shape==(2048,1)
            and qs.dtype==ws.dtype==torch.float32
            and all(t.device==x.device for t in (q,qs,w,ws,gate))
            and all(t.is_contiguous() for t in (q,qs,ws,gate))):
        raise ValueError('Unsupported shared down/gate tensors')
    y=x.new_empty((m,2048))
    shared_down_gate[(2048//bn,)](q.view(torch.int32),qs,w.t().view(torch.int32),ws,x,gate,y,m,x.stride(0),bn,num_warps=warps,enable_fp_fusion=False)
    return y


def _op(q:torch.Tensor,qs:torch.Tensor,w:torch.Tensor,ws:torch.Tensor,
        x:torch.Tensor,gate:torch.Tensor)->torch.Tensor:
    if 1<=q.shape[0]<=4:
        return shared_down_gate_mm(q,qs,w,ws,x,gate,bn=16,warps=4)
    from .low_latency_w8a8 import _small_mm
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    return torch.sigmoid(rocm_unquantized_gemm_impl(x,gate))*_small_mm(q,w,qs,ws,x.dtype)


def _fake(q,qs,w,ws,x,gate):
    return x.new_empty((x.shape[0],2048))


from vllm.utils.torch_utils import direct_register_custom_op
direct_register_custom_op('hcu_qwen4_shared_down_gate',_op,fake_impl=_fake)
