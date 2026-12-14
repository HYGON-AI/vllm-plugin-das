# SPDX-License-Identifier: Apache-2.0
"""Independent quant/shared-gate and routing CTA groups in one launch. Offline only.
Dense and routed quantization intentionally retain distinct rounding and zero rules.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def route_quant_parallel_cta(X,G,DQ,DS,RQ,RS,TW,TI,PAD,SX:tl.constexpr,SG:tl.constexpr,RENORM:tl.constexpr,HAS_PAD:tl.constexpr,WITH_ROUTE:tl.constexpr,SELECT:tl.constexpr,SHARED_GATE,SG_OUT,WITH_GATE:tl.constexpr,M:tl.constexpr):
    row=tl.program_id(0)
    if row<M:
        col=tl.arange(0,2048)
        x=tl.load(X+row*SX+col).to(tl.float32);amax=tl.max(tl.abs(x),0)
        inv=tl.where(amax==0.0,0.0,tl.div_rn(127.0,amax));scaled=x*inv
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[scaled],dtype=tl.float32,is_pure=True,pack=1)
        dq=tl.minimum(tl.maximum(nearest,-128.0),127.0).to(tl.int8)
        tl.store(DQ+row*2048+col,dq);tl.store(DS+row,tl.div_rn(amax,127.0))
        bounded=tl.maximum(amax,1e-10)
        rq=libdevice.round(x*(127.0/bounded)).to(tl.int8)
        tl.store(RQ+row*2048+col,rq);tl.store(RS+row,bounded/127.0)
        if WITH_GATE:
            gw=tl.load(SHARED_GATE+col).to(tl.float32)
            shared_gate=tl.sum(x*gw,0).to(tl.bfloat16).to(tl.float32)
            shared_gate=(1./(1.+libdevice.exp(-shared_gate))).to(tl.bfloat16)
            tl.store(SG_OUT+row,shared_gate)
    if WITH_ROUTE and row>=M:
        row-=M
        expert=tl.arange(0,256);logits=tl.load(G+row*SG+expert).to(tl.float32)
        prob=tl.exp(logits-tl.max(logits,0));prob/=tl.sum(prob,0)
        prob=tl.where((prob>=0.0)&(prob<=1.0),prob,0.0)
        keys=(prob.to(tl.uint32,bitcast=True).to(tl.uint64)<<32)|(255-expert).to(tl.uint64)
        if SELECT:
            keys=tl.topk(keys,8,descending=True)
            expert=tl.arange(0,8)
        else:
            keys=tl.sort(keys,descending=True)
        ids=255-(keys&0xFFFFFFFF).to(tl.int32);values=(keys>>32).to(tl.uint32).to(tl.float32,bitcast=True)
        if RENORM:
            denom=tl.sum(tl.where(expert<8,values,0.0),0);values/=tl.where(denom>0.0,denom,1.0)
        if HAS_PAD:ids=tl.where(tl.load(PAD+row),-1,ids)
        tl.store(TI+row*8+expert,ids,expert<8);tl.store(TW+row*8+expert,values,expert<8)

def quantize(x,logits=None,*,renormalize=True,padding=None,int64_ids=False,warps=4,select=True,resources=None,shared_gate=None,with_gate=True):
    assert x.ndim==2 and x.shape[1]==2048 and x.dtype==torch.bfloat16 and x.stride(1)==1 and x.is_cuda
    m=x.shape[0];dq=torch.empty((m,2048),device=x.device,dtype=torch.int8);rq=torch.empty_like(dq);ds=torch.empty((m,1),device=x.device,dtype=torch.float32);rs=torch.empty_like(ds)
    tw=torch.empty((m,8),device=x.device,dtype=torch.float32);ti=torch.empty((m,8),device=x.device,dtype=torch.int64 if int64_ids else torch.int32)
    sg=x.new_empty((m,)) if with_gate else x
    kernel=route_quant_parallel_cta[(m*(2 if logits is not None else 1),)](x,logits if logits is not None else x,dq,ds,rq,rs,tw,ti,padding,x.stride(0),logits.stride(0) if logits is not None else 0,renormalize,padding is not None,logits is not None,select,shared_gate,sg,with_gate,m,num_warps=warps,enable_fp_fusion=True)
    if resources is not None:resources.update(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    return dq,ds,rq,rs,tw,ti,sg
