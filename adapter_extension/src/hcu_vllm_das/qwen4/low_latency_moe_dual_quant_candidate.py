# SPDX-License-Identifier: Apache-2.0
"""Explicit tiny-MoE dataflow experiment; no serving hook is installed."""
import torch
from .low_latency_route_dual_quant_candidate import quantize
from .low_latency_w8a8 import _small_mm
from .low_latency_w8a8_shared import shared_silu_quant
from .low_latency_shared_down_gate import shared_down_gate_mm
from .low_latency_int8_packed_swizzle_candidate import (
    packed_gate_route_swizzle,packed_down_route_swizzle,packed_down_sum,
)
from .low_latency_w8a8_fused import fused_silu_quant

def routed_from_quant(x,q,qs,w1,w2,s1,s2,weights,ids):
    from vllm import _custom_ops as ops
    m=x.shape[0];first=torch.empty((m*8,1024),device=x.device,dtype=x.dtype)
    packed_gate_route_swizzle[(256,m*8)](q.view(torch.int32),qs,w1.view(torch.int32),s1,ids,first,4,m,True,num_warps=1)
    bq,bs=fused_silu_quant(first);out=torch.empty_like(x)
    if m<=2:
        packed_down_sum[(256,m)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,out,8,num_warps=4)
    else:
        second=torch.empty((m,8,2048),device=x.device,dtype=x.dtype)
        packed_down_route_swizzle[(128,m*8)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,second,16,m,True,num_warps=4)
        ops.moe_sum(second,out)
    return out

def moe(x,gate,w1,w2,s1,s2,up,ups,down,downs,shared_gate,*,renormalize=True,padding=None):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    logits=rocm_unquantized_gemm_impl(x,gate)
    dq,ds,rq,rs,weights,ids=quantize(x,logits,renormalize=renormalize,padding=padding)
    shared_up=_small_mm(dq,up,ds,ups,x.dtype)
    sq,ss=shared_silu_quant(shared_up)
    shared=shared_down_gate_mm(sq,ss,down,downs,x,shared_gate,bn=16,warps=4)
    routed=routed_from_quant(x,rq,rs,w1,w2,s1,s2,weights,ids)
    return shared+routed
