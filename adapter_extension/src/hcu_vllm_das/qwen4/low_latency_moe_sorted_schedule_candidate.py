# SPDX-License-Identifier: Apache-2.0
"""Joint shared/routed projection launches with explicit quantization contracts."""
import torch
import triton
import triton.language as tl
from .low_latency_int8_packed_swizzle_candidate import _dot4


@triton.jit
def joint_gate_ordered(DQ,DS,RQ,RS,W,WS,U,US,IDS,FIRST,SHARED,M:tl.constexpr,BN:tl.constexpr,ORDER,SORT:tl.constexpr,GROUP:tl.constexpr):
    pid=tl.program_id(0);group=(pid//GROUP)%(M*8+1);nt=(pid//(GROUP*(M*8+1)))*GROUP+pid%GROUP;n=nt*BN+tl.arange(0,BN);k=tl.arange(0,512)
    if group==M*8:
        w=tl.load(U+n[:,None]*512+k[None,:]);ws=tl.load(US+n)
        for token in tl.static_range(M):
            q=tl.load(DQ+token*512+k);scale=tl.load(DS+token)
            acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
            tl.store(SHARED+token*1024+n,(acc*scale)*ws)
    else:
        route=tl.load(ORDER+group) if SORT else (group%M)*8+group//M;token=route//8
        expert=tl.load(IDS+route);valid=(expert>=0)&(expert<256);expert=tl.where(valid,expert,0).to(tl.int32)
        w=tl.load(W+expert*(1024*512)+n[:,None]*512+k[None,:],valid,0)
        q=tl.load(RQ+token*512+k);scale=tl.load(RS+token);ws=tl.load(WS+expert*1024+n,valid,0)
        acc=tl.sum(_dot4(w,q[None,:]),1).to(tl.float32)
        tl.store(FIRST+route*1024+n,(acc*scale)*ws)


@triton.jit
def joint_down_ordered(SQ,SS,RQ,RS,W,WS,D,DS,SG,IDS,TW,SECOND,SHARED,M:tl.constexpr,BN:tl.constexpr,ORDER,SORT:tl.constexpr,GROUP:tl.constexpr):
    pid=tl.program_id(0);group=(pid//GROUP)%(M*8+1);nt=(pid//(GROUP*(M*8+1)))*GROUP+pid%GROUP;n=nt*BN+tl.arange(0,BN);k=tl.arange(0,128)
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


@triton.jit
def sort_routes(IDS,ORDER,M:tl.constexpr):
    r=tl.arange(0,32);ids=tl.load(IDS+r,r<M*8,0)
    ids=tl.where((ids>=0)&(ids<256),ids,256)
    key=tl.where(r<M*8,ids*32+r,0x7fffffff)
    key=tl.sort(key,descending=False)
    tl.store(ORDER+r,key%32,r<M*8)

def moe(x,gate,w1,w2,s1,s2,up,ups,down,downs,shared_gate,*,sorted_routes=True,gate_group=1,down_group=1,resources=None):
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from .low_latency_route_quant_parallel_candidate import quantize
    from .low_latency_moe_pair_quant_candidate import quantize_pair
    from .low_latency_moe_finish_candidate import moe_sum_shared
    m=x.shape[0];assert m==3
    assert 256%gate_group==0 and 64%down_group==0
    logits=rocm_unquantized_gemm_impl(x,gate)
    dq,ds,rq,rs,weights,ids,sg=quantize(x,logits,shared_gate=shared_gate)
    order=torch.empty((m*8,),device=x.device,dtype=torch.int32) if sorted_routes else ids
    if sorted_routes:sort_routes[(1,)](ids,order,m,num_warps=1)
    first=x.new_empty((m*8,1024));shared_up=x.new_empty((m,1024))
    kernel=joint_gate_ordered[(256*(m*8+1),)](dq.view(torch.int32),ds,rq.view(torch.int32),rs,w1.view(torch.int32),s1,up.t().view(torch.int32),ups,ids,first,shared_up,m,4,order,sorted_routes,gate_group,num_warps=1)
    if resources is not None:resources['gate']=dict(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    sq,ss,bq,bs=quantize_pair(shared_up,first);out=torch.empty_like(x);shared=torch.empty_like(x);second=x.new_empty((m,8,2048))
    kernel=joint_down_ordered[(64*(m*8+1),)](sq.view(torch.int32),ss,bq.view(torch.int32),bs,w2.view(torch.int32),s2,down.t().view(torch.int32),downs,sg,ids,weights,second,shared,m,32,order,sorted_routes,down_group,num_warps=4,enable_fp_fusion=False)
    if resources is not None:resources['down']=dict(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    moe_sum_shared[(8,m)](second,shared,out,256,num_warps=4)
    return out
