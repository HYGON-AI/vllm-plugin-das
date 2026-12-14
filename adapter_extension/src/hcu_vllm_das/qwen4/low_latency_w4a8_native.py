# SPDX-License-Identifier: Apache-2.0
"""Qwen4 tiny decode with native packed INT4 GEMMs and explicit routes."""
import torch
import triton
import triton.language as tl
import aiter.fused_moe_c as moec
from hcu_vllm_das.slimquant_packed_aiter import prepare_packed_provider_inputs

@triton.jit
def route_slots(IDS,SORTED,EXPERTS,COUNT,R:tl.constexpr,BM:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    tl.store(SORTED+i,tl.where(i%BM==0,i//BM,R),i<R*BM)
    if tl.program_id(0)==0:
        r=tl.arange(0,triton.next_power_of_2(R))
        tl.store(EXPERTS+r,tl.load(IDS+r,r<R,0),r<R)
        tl.store(COUNT,R*BM)

def routes(ids,bm):
    r=ids.numel()
    sorted_ids=torch.empty((r*bm,),device=ids.device,dtype=torch.int32)
    experts=torch.empty((r,),device=ids.device,dtype=torch.int32)
    count=torch.empty((1,),device=ids.device,dtype=torch.int32)
    route_slots[(triton.cdiv(r*bm,256),)](ids,sorted_ids,experts,count,r,bm,256,num_warps=4)
    return sorted_ids,experts,count

def experts(x,w1,w2,prepared,weights,ids):
    x,weights,ids=prepare_packed_provider_inputs(x,weights,ids)
    m,k=x.shape;topk=ids.shape[1];n=w1.shape[1]
    configs=[moec.try_get_optimal_moe_config_marlin(w1.shape,w2.shape,topk,'int8_w4a8',m,is_bottom=b,use_moe_wna16_cuda=True) for b in [False,True]]
    a=x
    a1_scale=None
    route=routes(ids,configs[0]['BLOCK_SIZE_M'])
    first=torch.empty((m,topk,n),device=x.device,dtype=x.dtype)
    act=torch.empty((m*topk,n//2),device=x.device,dtype=x.dtype)
    second=torch.empty((m,topk,k),device=x.device,dtype=x.dtype)
    out=torch.empty_like(x)
    flags=dict(compute_type=tl.bfloat16,use_fp8_w8a8=False,use_int8_w8a8=False,use_int8_w4a8=True,use_fp4_w4a8=False,use_int8_w8a16=False,use_int4_w4a16=False,use_fp4_w4a16=False,use_int4_w4a16_base=False,use_w16a16=False)
    c=configs[0]
    moec.invoke_fused_moe_kernel_marlin(a,w1.view(torch.int8),first,a1_scale,prepared.w1_scale,None,weights,ids,*route,False,topk,int(c['MODE']),c,is_bottom=False,selected_m_key=c.get('selected_m_key'),**flags)
    moec.moe_c_silu_and_mul(act,first.view(m*topk,n))
    if configs[1]['BLOCK_SIZE_M']!=configs[0]['BLOCK_SIZE_M']:route=routes(ids,configs[1]['BLOCK_SIZE_M'])
    c=configs[1]
    moec.invoke_fused_moe_kernel_marlin(act,w2.view(torch.int8),second,None,prepared.w2_scale,None,weights,ids,*route,True,topk,int(c['MODE']),c,is_bottom=True,selected_m_key=c.get('selected_m_key'),**flags)
    moec.triton_moe_sum(second,out,1.0)
    return out
