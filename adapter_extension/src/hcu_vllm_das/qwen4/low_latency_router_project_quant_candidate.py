# SPDX-License-Identifier: Apache-2.0
"""Offline horizontal router GEMM/input-quant fusion, with separate exact top-k math."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def router_project_quant(X,G,P,DQ,DS,RQ,RS,SGW,SGO,M:tl.constexpr,SX:tl.constexpr,
                         BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    pid=tl.program_id(0)
    if pid<(256//BN)*SPLIT:
        split=pid//(256//BN);ni=(pid%(256//BN))*BN+tl.arange(0,BN)
        mi=tl.arange(0,16);ki=tl.arange(0,BK);acc=tl.zeros((16,BN),tl.float32)
        for chunk in range(2048//(SPLIT*BK)):
            kk=split*(2048//SPLIT)+chunk*BK+ki
            x=tl.load(X+mi[:,None]*SX+kk[None,:],mi[:,None]<M,0)
            w=tl.load(G+ni[None,:]*2048+kk[:,None])
            acc+=tl.dot(x,w)
        tl.store(P+(split*M+mi[:,None])*256+ni[None,:],acc,mi[:,None]<M)
    else:
        row=pid-(256//BN)*SPLIT;col=tl.arange(0,2048)
        x=tl.load(X+row*SX+col).to(tl.float32);amax=tl.max(tl.abs(x),0)
        inv=tl.where(amax==0.,0.,tl.div_rn(127.,amax));scaled=x*inv
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[scaled],dtype=tl.float32,is_pure=True,pack=1)
        dq=tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8)
        tl.store(DQ+row*2048+col,dq);tl.store(DS+row,tl.div_rn(amax,127.))
        bounded=tl.maximum(amax,1e-10);rq=libdevice.round(x*(127./bounded)).to(tl.int8)
        tl.store(RQ+row*2048+col,rq);tl.store(RS+row,bounded/127.)
        gw=tl.load(SGW+col).to(tl.float32)
        gate=tl.sum(x*gw,0).to(tl.bfloat16).to(tl.float32)
        gate=(1./(1.+libdevice.exp(-gate))).to(tl.bfloat16)
        tl.store(SGO+row,gate)


@triton.jit
def finish_router(P,LOGITS,TW,TI,PAD,M:tl.constexpr,SPLIT:tl.constexpr,RENORM:tl.constexpr,HAS_PAD:tl.constexpr):
    row=tl.program_id(0);expert=tl.arange(0,256);logits=tl.zeros((256,),tl.float32)
    for split in tl.static_range(SPLIT):logits+=tl.load(P+(split*M+row)*256+expert)
    rounded=logits.to(tl.bfloat16);tl.store(LOGITS+row*256+expert,rounded)
    logits=rounded.to(tl.float32)
    prob=tl.exp(logits-tl.max(logits,0));prob/=tl.sum(prob,0)
    prob=tl.where((prob>=0.)&(prob<=1.),prob,0.)
    keys=(prob.to(tl.uint32,bitcast=True).to(tl.uint64)<<32)|(255-expert).to(tl.uint64)
    keys=tl.topk(keys,8,descending=True);expert8=tl.arange(0,8)
    ids=255-(keys&0xffffffff).to(tl.int32);values=(keys>>32).to(tl.uint32).to(tl.float32,bitcast=True)
    # Retained SELECT=True path reduces the eight selected probabilities.
    if RENORM:
        denom=tl.sum(values,0);values/=tl.where(denom>0.,denom,1.)
    if HAS_PAD:ids=tl.where(tl.load(PAD+row),-1,ids)
    tl.store(TI+row*8+expert8,ids);tl.store(TW+row*8+expert8,values)


def quantize(x,gate,shared_gate,*,bn=32,bk=128,split=4,warps=4,stages=1,renormalize=True,padding=None,resources=None,diagnostics=False):
    m=x.shape[0]
    assert m==3 and x.shape==(3,2048) and gate.shape==(256,2048)
    assert gate.is_contiguous() and shared_gate.numel()==2048
    p=torch.empty((split,m,256),device=x.device,dtype=torch.float32)
    dq=torch.empty((m,2048),device=x.device,dtype=torch.int8);rq=torch.empty_like(dq)
    ds=torch.empty((m,1),device=x.device,dtype=torch.float32);rs=torch.empty_like(ds)
    weights=torch.empty((m,8),device=x.device,dtype=torch.float32);ids=torch.empty((m,8),device=x.device,dtype=torch.int32)
    sg=x.new_empty((m,));logits=x.new_empty((m,256))
    first=router_project_quant[(256//bn*split+m,)](x,gate,p,dq,ds,rq,rs,shared_gate,sg,m,x.stride(0),bn,bk,split,num_warps=warps,num_stages=stages,enable_fp_fusion=True)
    last=finish_router[(m,)](p,logits,weights,ids,padding,m,split,renormalize,padding is not None,num_warps=4,enable_fp_fusion=True)
    if resources is not None:
        for name,k in [('projection_quant',first),('finish_router',last)]:resources[name]=dict(regs=k.n_regs,spills=k.n_spills,shared=k.metadata.shared)
    result=(dq,ds,rq,rs,weights,ids,sg)
    return (result,dict(logits=logits,partial=p)) if diagnostics else result


def moe(x,gate,w1,w2,s1,s2,up,ups,down,downs,shared_gate,*,renormalize=True,padding=None,resources=None):
    from .low_latency_moe_sorted_schedule_candidate import joint_gate_ordered,joint_down_ordered
    from .low_latency_moe_pair_quant_candidate import quantize_pair
    from .low_latency_moe_finish_candidate import moe_sum_shared
    m=x.shape[0];assert m==3
    dq,ds,rq,rs,weights,ids,sg=quantize(x,gate,shared_gate,bn=32,bk=128,split=8,warps=4,stages=1,renormalize=renormalize,padding=padding,resources=resources)
    first=x.new_empty((m*8,1024));shared_up=x.new_empty((m,1024))
    joint_gate_ordered[(256*(m*8+1),)](dq.view(torch.int32),ds,rq.view(torch.int32),rs,w1.view(torch.int32),s1,up.t().view(torch.int32),ups,ids,first,shared_up,m,4,ids,False,32,num_warps=1)
    sq,ss,bq,bs=quantize_pair(shared_up,first);out=torch.empty_like(x);shared=torch.empty_like(x);second=x.new_empty((m,8,2048))
    joint_down_ordered[(64*(m*8+1),)](sq.view(torch.int32),ss,bq.view(torch.int32),bs,w2.view(torch.int32),s2,down.t().view(torch.int32),downs,sg,ids,weights,second,shared,m,32,ids,False,32,num_warps=4,enable_fp_fusion=False)
    moe_sum_shared[(8,m)](second,shared,out,256,num_warps=4)
    return out
