# SPDX-License-Identifier: Apache-2.0
"""Joint shared/routed projection launches with explicit quantization contracts."""
import torch
import triton
import triton.language as tl
from .low_latency_int8_packed_swizzle_candidate import _dot4


@triton.jit
def joint_gate(DQ,DS,RQ,RS,W,WS,U,US,IDS,FIRST,SHARED,M:tl.constexpr,BN:tl.constexpr):
    group=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN);k=tl.arange(0,512)
    if group==M*8:
        w=tl.load(U+n[:,None]*512+k[None,:]);ws=tl.load(US+n)
        for token in tl.static_range(M):
            q=tl.load(DQ+token*512+k);scale=tl.load(DS+token)
            acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
            tl.store(SHARED+token*1024+n,(acc*scale)*ws)
    else:
        route=(group%M)*8+group//M;token=route//8
        expert=tl.load(IDS+route);valid=(expert>=0)&(expert<256);expert=tl.where(valid,expert,0).to(tl.int32)
        w=tl.load(W+expert*(1024*512)+n[:,None]*512+k[None,:],valid,0)
        q=tl.load(RQ+token*512+k);scale=tl.load(RS+token);ws=tl.load(WS+expert*1024+n,valid,0)
        acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
        tl.store(FIRST+route*1024+n,(acc*scale)*ws)


@triton.jit
def joint_down(SQ,SS,RQ,RS,W,WS,D,DS,SG,IDS,TW,SECOND,SHARED,M:tl.constexpr,BN:tl.constexpr):
    group=tl.program_id(1);n=tl.program_id(0)*BN+tl.arange(0,BN);k=tl.arange(0,128)
    if group==M*8:
        w=tl.load(D+n[:,None]*128+k[None,:]);ws=tl.load(DS+n)
        for token in tl.static_range(M):
            q=tl.load(SQ+token*128+k);scale=tl.load(SS+token);gate=tl.load(SG+token).to(tl.float32)
            acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
            value=((acc*scale)*ws).to(tl.bfloat16).to(tl.float32)
            tl.store(SHARED+token*2048+n,value*gate)
    else:
        route=(group%M)*8+group//M
        expert=tl.load(IDS+route);valid=(expert>=0)&(expert<256);expert=tl.where(valid,expert,0).to(tl.int32)
        w=tl.load(W+expert*(2048*128)+n[:,None]*128+k[None,:],valid,0)
        q=tl.load(RQ+route*128+k);scale=tl.load(RS+route);ws=tl.load(WS+expert*2048+n,valid,0);tw=tl.load(TW+route)
        acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
        tl.store(SECOND+route*2048+n,((acc*scale)*ws)*tw)


def moe(x,gate,w1,w2,s1,s2,up,ups,down,downs,shared_gate,*,renormalize=True,padding=None,joint_up=True,joint_down_enabled=None,gate_bn=4,gate_warps=1,down_bn=16,down_warps=4,resources=None,pair_quant=True,diagnostic_key=None):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    import os
    if os.getenv('HCU_QWEN4_ROUTE_QUANT_PARALLEL','1')=='1':
        from .low_latency_route_quant_parallel_candidate import quantize
    else:
        from .low_latency_route_shared_gate_candidate import quantize
    from .low_latency_w8a8 import _small_mm
    from .low_latency_moe_pair_quant_candidate import quantize_pair
    from .low_latency_shared_down_gate import shared_down_gate_mm
    from .low_latency_int8_packed_swizzle_candidate import packed_gate_route_swizzle,packed_down_route_swizzle
    from .low_latency_moe_finish_candidate import moe_sum_shared,packed_down_sum_shared
    m=x.shape[0]
    if joint_down_enabled is None:joint_down_enabled=m>=2
    logits=rocm_unquantized_gemm_impl(x,gate)
    dq,ds,rq,rs,weights,ids,sg=quantize(x,logits,shared_gate=shared_gate,renormalize=renormalize,padding=padding,with_gate=joint_down_enabled)
    if diagnostic_key is not None:
        from .real_moe_route_diagnostic import observe
        observe(diagnostic_key,x,ids,weights)
    # Only change launch scheduling for the qualified M3 projection profile.
    # All quantization, routing, BF16 boundaries and reductions remain unchanged.
    tile_group = int(os.getenv('HCU_QWEN4_MOE_SCHEDULE_GROUP', '32'))
    scheduled = (tile_group in (16, 32) and m == 3 and joint_up
                 and joint_down_enabled and gate_bn == 4 and gate_warps == 1
                 and down_bn == 32 and down_warps == 4)
    if scheduled:
        from .low_latency_moe_sorted_schedule_candidate import joint_gate_ordered, joint_down_ordered
    first=x.new_empty((m*8,1024))
    if joint_up:
        shared_up=x.new_empty((m,1024))
        if scheduled:
            kernel=joint_gate_ordered[((1024//gate_bn)*(m*8+1),)](dq.view(torch.int32),ds,rq.view(torch.int32),rs,w1.view(torch.int32),s1,up.t().view(torch.int32),ups,ids,first,shared_up,m,gate_bn,ids,False,tile_group,num_warps=gate_warps)
        else:
            kernel=joint_gate[(1024//gate_bn,m*8+1)](dq.view(torch.int32),ds,rq.view(torch.int32),rs,w1.view(torch.int32),s1,up.t().view(torch.int32),ups,ids,first,shared_up,m,gate_bn,num_warps=gate_warps)
        if resources is not None:resources['gate']=dict(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    else:
        shared_up=_small_mm(dq,up,ds,ups,x.dtype)
        packed_gate_route_swizzle[(256,m*8)](rq.view(torch.int32),rs,w1.view(torch.int32),s1,ids,first,4,m,True,num_warps=1)
    sq,ss,bq,bs=quantize_pair(shared_up,first);out=torch.empty_like(x)
    if joint_down_enabled:
        shared=torch.empty_like(x);second=x.new_empty((m,8,2048))
        if scheduled:
            kernel=joint_down_ordered[((2048//down_bn)*(m*8+1),)](sq.view(torch.int32),ss,bq.view(torch.int32),bs,w2.view(torch.int32),s2,down.t().view(torch.int32),downs,sg,ids,weights,second,shared,m,down_bn,ids,False,tile_group,num_warps=down_warps,enable_fp_fusion=False)
        else:
            kernel=joint_down[(2048//down_bn,m*8+1)](sq.view(torch.int32),ss,bq.view(torch.int32),bs,w2.view(torch.int32),s2,down.t().view(torch.int32),downs,sg,ids,weights,second,shared,m,down_bn,num_warps=down_warps,enable_fp_fusion=False)
        if resources is not None:resources['down']=dict(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
        if m<=2:
            # Tiny retained path uses a tree over routes rather than a sequential sum.
            sum_tree_shared[(8,m)](second,shared,out,num_warps=4)
        else:moe_sum_shared[(8,m)](second,shared,out,256,num_warps=4)
    else:
        shared=shared_down_gate_mm(sq,ss,down,downs,x,shared_gate,bn=16,warps=4)
        if m<=2:packed_down_sum_shared[(256,m)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,shared,out,8,num_warps=4)
        else:
            second=x.new_empty((m,8,2048));packed_down_route_swizzle[(128,m*8)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,second,16,m,True,num_warps=4);moe_sum_shared[(8,m)](second,shared,out,256,num_warps=4)
    return out


@triton.jit
def sum_tree_shared(SECOND,SHARED,OUT):
    n=tl.program_id(0)*256+tl.arange(0,256);token=tl.program_id(1);r=tl.arange(0,8)
    v=tl.load(SECOND+(token*8+r[:,None])*2048+n[None,:]).to(tl.float32)
    summed=tl.sum(v,0).to(tl.bfloat16).to(tl.float32)
    shared=tl.load(SHARED+token*2048+n).to(tl.float32)
    tl.store(OUT+token*2048+n,shared+summed)
