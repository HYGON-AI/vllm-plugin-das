# SPDX-License-Identifier: Apache-2.0
"""Qwen4 M3 packed W4A8 fusion preserving native activation quantization."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import aiter.fused_moe_c as moec
from hcu_vllm_das.qwen4.low_latency_int8_packed_swizzle_candidate import _dot4 as _shared_up_dot4
from hcu_vllm_das.qwen4.low_latency_int8_packed import _dot4 as _shared_down_dot4


@triton.jit
def _project_quant(X,G,P,DQ,DS,RQ,RS,M:tl.constexpr,SX:tl.constexpr,
                   BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr):
    pid=tl.program_id(0)
    if pid<(256//BN)*SPLIT:
        split=pid//(256//BN);ni=(pid%(256//BN))*BN+tl.arange(0,BN)
        mi=tl.arange(0,16);ki=tl.arange(0,BK);acc=tl.zeros((16,BN),tl.float32)
        for chunk in range(2048//(SPLIT*BK)):
            kk=split*(2048//SPLIT)+chunk*BK+ki
            x=tl.load(X+mi[:,None]*SX+kk[None,:],mi[:,None]<M,0)
            weight=tl.load(G+ni[None,:]*2048+kk[:,None])
            acc+=tl.dot(x,weight)
        tl.store(P+(split*M+mi[:,None])*256+ni[None,:],acc,mi[:,None]<M)
    else:
        row=pid-(256//BN)*SPLIT;k=tl.arange(0,2048)
        x=tl.load(X+row*SX+k).to(tl.float32);amax=tl.max(tl.abs(x),0)
        dense_inv=tl.where(amax==0.,0.,tl.div_rn(127.,amax))
        bounded=tl.maximum(amax,1e-10);routed_inv=tl.div_rn(127.,bounded)
        dense=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[x*dense_inv],dtype=tl.float32,is_pure=True,pack=1)
        routed=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[x*routed_inv],dtype=tl.float32,is_pure=True,pack=1)
        tl.store(DQ+row*2048+k,tl.minimum(tl.maximum(dense,-128.),127.).to(tl.int8))
        tl.store(RQ+row*2048+k,tl.minimum(tl.maximum(routed,-128.),127.).to(tl.int8))
        tl.store(DS+row,tl.div_rn(amax,127.))
        tl.store(RS+row,bounded*(1./127.))


def project_and_quant(x,gate):
    m=x.shape[0];split=8
    p=torch.empty((split,m,256),device=x.device,dtype=torch.float32)
    dq=torch.empty((m,2048),device=x.device,dtype=torch.int8);rq=torch.empty_like(dq)
    ds=torch.empty((m,1),device=x.device,dtype=torch.float32);rs=torch.empty_like(ds)
    _project_quant[(8*split+m,)](x,gate,p,dq,ds,rq,rs,m,x.stride(0),32,128,split,num_warps=4,num_stages=1,enable_fp_fusion=True)
    return p,dq,ds,rq,rs


@triton.jit
def _finish_route(P,DQ,DS,Q,S,TW,TI,SORTED,EXPERTS,COUNT,PAD,
                  M:tl.constexpr,SPLIT:tl.constexpr,RENORM:tl.constexpr,HAS_PAD:tl.constexpr):
    row=tl.program_id(0);e=tl.arange(0,256);logits=tl.zeros((256,),tl.float32)
    for split in tl.static_range(SPLIT):logits+=tl.load(P+(split*M+row)*256+e)
    logits=logits.to(tl.bfloat16).to(tl.float32)
    prob=tl.exp(logits-tl.max(logits,0));prob/=tl.sum(prob,0)
    prob=tl.where((prob>=0.)&(prob<=1.),prob,0.)
    keys=(prob.to(tl.uint32,bitcast=True).to(tl.uint64)<<32)|(255-e).to(tl.uint64)
    keys=tl.topk(keys,8,descending=True);r=tl.arange(0,8)
    ids=255-(keys&0xffffffff).to(tl.int32)
    weights=(keys>>32).to(tl.uint32).to(tl.float32,bitcast=True)
    if RENORM:
        denom=tl.sum(weights,0);weights/=tl.where(denom>0.,denom,1.)
    valid=not HAS_PAD
    if HAS_PAD:valid=tl.load(PAD+row)==0
    ids=tl.where(valid,ids,0);weights=tl.where(valid,weights,0.)
    tl.store(TI+row*8+r,ids);tl.store(TW+row*8+r,weights)
    tl.store(EXPERTS+row*8+r,ids)
    pos=tl.arange(0,128)
    tl.store(SORTED+row*128+pos,tl.where(pos%16==0,row*8+pos//16,M*8))
    k=tl.arange(0,2048)
    tl.store(Q+row*2048+k,tl.where(valid,tl.load(DQ+row*2048+k),0))
    tl.store(S+row,tl.where(valid,tl.load(DS+row),0.))
    if row==0:tl.store(COUNT,M*128)


@triton.jit
def _pair_quant(FIRST,SHARED,RQ,RS,SQ,SS,RA,SA,R:tl.constexpr,M:tl.constexpr,DEBUG:tl.constexpr):
    row=tl.program_id(0);k=tl.arange(0,512)
    if row<R:
        gate=tl.load(FIRST+row*1024+k).to(tl.float32)
        up=tl.load(FIRST+row*1024+512+k).to(tl.float32)
        denominator=1.+tl.exp2(-gate*1.4426950408889634)
        inv=tl.inline_asm_elementwise('v_rcp_f32 $0, $1',constraints='=v,v',args=[denominator],dtype=tl.float32,is_pure=True,pack=1)
        silu=(gate*inv).to(tl.bfloat16).to(tl.float32)
        activated=(silu*up).to(tl.bfloat16).to(tl.float32)
        amax=tl.maximum(tl.max(tl.abs(activated),0),1e-10)
        multiplier=tl.div_rn(127.,amax)
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[activated*multiplier],dtype=tl.float32,is_pure=True,pack=1)
        tl.store(RQ+row*512+k,tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8))
        tl.store(RS+row,amax*(1./127.))
        if DEBUG:tl.store(RA+row*512+k,activated)
    else:
        row-=R
        gate=tl.load(SHARED+row*1024+k).to(tl.float32)
        up=tl.load(SHARED+row*1024+512+k).to(tl.float32)
        activated=((gate/(1.+libdevice.exp(-gate)))*up).to(tl.bfloat16).to(tl.float32)
        amax=tl.max(tl.abs(activated),0)
        multiplier=tl.where(amax==0.,0.,tl.div_rn(127.,amax))
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[activated*multiplier],dtype=tl.float32,is_pure=True,pack=1)
        tl.store(SQ+row*512+k,tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8))
        tl.store(SS+row,tl.div_rn(amax,127.))
        if DEBUG:tl.store(SA+row*512+k,activated)


def pair_quant(first,shared,*,debug=False):
    r,m=first.shape[0],shared.shape[0]
    rq=torch.empty((r,512),device=first.device,dtype=torch.int8)
    rs=torch.empty((r,1),device=first.device,dtype=torch.float32)
    sq=torch.empty((m,512),device=first.device,dtype=torch.int8)
    ss=torch.empty((m,1),device=first.device,dtype=torch.float32)
    ra=first.new_empty((r,512)) if debug else rq
    sa=shared.new_empty((m,512)) if debug else sq
    _pair_quant[(r+m,)](first,shared,rq,rs,sq,ss,ra,sa,r,m,debug,num_warps=2,enable_fp_fusion=False)
    return (rq,rs,sq,ss,ra,sa) if debug else (rq,rs,sq,ss)


@triton.jit
def _finish_route_shared_up(P,RQ,RS,Q,S,TW,TI,SORTED,EXPERTS,COUNT,PAD,DQ,DS,UP,UPS,GU,
                             RENORM:tl.constexpr,HAS_PAD:tl.constexpr,CANONICAL_SCALES:tl.constexpr):
    pid=tl.program_id(0)
    if pid<3:
        _finish_route(P,RQ,RS,Q,S,TW,TI,SORTED,EXPERTS,COUNT,PAD,3,8,RENORM,HAS_PAD)
    else:
        n=(pid-3)*8+tl.arange(0,8)
        k=tl.arange(0,512)
        w=tl.load(UP+n[:,None]*512+k[None,:])
        ws=tl.load(UPS+n)
        for row in tl.static_range(3):
            q=tl.load(DQ+row*512+k)
            acc=tl.sum(_shared_up_dot4(w,q[None,:]),axis=1).to(tl.float32)
            if CANONICAL_SCALES:
                value=(acc*tl.load(DS+row))*ws
            else:
                # SlimQuant's hipBLASLt epilogue combines both scales.
                scale=tl.load(DS+row)*ws
                value=acc*scale
            tl.store(GU+row*1024+n,value)


def finish_route_shared_up(p,dq,ds,rq,rs,up,ups,padding,renormalize,canonical_scales=False):
    q=torch.empty_like(rq);s=torch.empty_like(rs)
    weights=torch.empty((3,8),device=q.device,dtype=torch.float32)
    ids=torch.empty((3,8),device=q.device,dtype=torch.int32)
    sorted_ids=torch.empty((384,),device=q.device,dtype=torch.int32)
    experts=torch.empty((24,),device=q.device,dtype=torch.int32)
    count=torch.empty((1,),device=q.device,dtype=torch.int32)
    shared_up=torch.empty((3,1024),device=q.device,dtype=torch.bfloat16)
    _finish_route_shared_up[(131,)](p,rq,rs,q,s,weights,ids,sorted_ids,experts,count,padding,
        dq.view(torch.int32),ds,up.t().view(torch.int32),ups,shared_up,renormalize,padding is not None,canonical_scales,
        num_warps=4,num_stages=1,enable_fp_fusion=not canonical_scales)
    return q,s,weights,ids,sorted_ids,experts,count,shared_up

@triton.jit
def _pair_quant_down_gate(FIRST,GU,RQ,RS,W,WS,X,G,Y,SX:tl.constexpr,BN:tl.constexpr):
    pid=tl.program_id(0)
    if pid<24:
        _pair_quant(FIRST,GU,RQ,RS,RQ,RS,RQ,RQ,24,3,False)
    else:
        n=(pid-24)*BN+tl.arange(0,BN)
        k=tl.arange(0,128);a=tl.arange(0,512);h=tl.arange(0,2048)
        w=tl.load(W+n[:,None]*128+k[None,:]);ws=tl.load(WS+n)
        gw=tl.load(G+h).to(tl.float32)
        for m in tl.static_range(3):
            gate=tl.load(GU+m*1024+a).to(tl.float32)
            up=tl.load(GU+m*1024+512+a).to(tl.float32)
            activated=((gate/(1.+libdevice.exp(-gate)))*up).to(tl.bfloat16).to(tl.float32)
            amax=tl.max(tl.abs(activated),0)
            multiplier=tl.where(amax==0.,0.,tl.div_rn(127.,amax))
            nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[activated*multiplier],dtype=tl.float32,is_pure=True,pack=1)
            q=tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8).to(tl.int32).to(tl.uint32)&255
            bytes4=tl.reshape(q,(128,4));shifts=tl.arange(0,4)*8
            packed=tl.sum(bytes4<<shifts[None,:],axis=1).to(tl.int32)
            acc=tl.sum(_shared_down_dot4(w,packed[None,:]),axis=1).to(tl.float32)
            scale=tl.div_rn(amax,127.)
            down=((acc*scale)*ws).to(tl.bfloat16).to(tl.float32)
            xv=tl.load(X+m*SX+h).to(tl.float32)
            expert_gate=tl.sum(xv*gw,0).to(tl.bfloat16).to(tl.float32)
            expert_gate=(1./(1.+libdevice.exp(-expert_gate))).to(tl.bfloat16).to(tl.float32)
            tl.store(Y+m*2048+n,down*expert_gate)

def pair_quant_shared_down(first,shared_up,down,scales,x,gate):
    bn=32
    rq=torch.empty((24,512),device=x.device,dtype=torch.int8);rs=torch.empty((24,1),device=x.device,dtype=torch.float32);shared=torch.empty((3,2048),device=x.device,dtype=torch.bfloat16)
    _pair_quant_down_gate[(24+2048//bn,)](first,shared_up,rq,rs,down.t().view(torch.int32),scales,x,gate,shared,x.stride(0),bn,num_warps=4,enable_fp_fusion=False)
    return rq,rs,shared

def block(x,gate,w1,w2,prepared,up,ups,down,downs,shared_gate,*,renormalize=True,padding=None,canonical_scales=False):
    from hcu_vllm_das.qwen4.low_latency_moe_finish_candidate import moe_sum_shared
    assert x.shape==(3,2048)
    m=3;topk=8;n=1024;k=2048;split=8
    configs=[moec.try_get_optimal_moe_config_marlin(w1.shape,w2.shape,topk,'int8_w4a8',m,is_bottom=b,use_moe_wna16_cuda=True) for b in [False,True]]
    assert all(c['BLOCK_SIZE_M']==16 for c in configs)
    # Qualified gfx938 N=2048/K=512 channelwise native down profile.
    configs[1]=dict(configs[1],MODE=21201102)
    p,dq,ds,rq,rs=project_and_quant(x,gate)
    q,s,weights,ids,sorted_ids,experts,count,shared_up=finish_route_shared_up(
        p,dq,ds,rq,rs,up,ups,padding,renormalize,canonical_scales)
    route=(sorted_ids,experts,count)
    first=x.new_empty((m,topk,n));second=x.new_empty((m,topk,k));out=torch.empty_like(x)
    flags=dict(compute_type=tl.bfloat16,use_fp8_w8a8=False,use_int8_w8a8=False,use_int8_w4a8=True,use_fp4_w4a8=False,use_int8_w8a16=False,use_int4_w4a16=False,use_fp4_w4a16=False,use_int4_w4a16_base=False,use_w16a16=False)
    c=configs[0]
    moec.invoke_fused_moe_kernel_marlin(q,w1.view(torch.int8),first,s,prepared.w1_scale,None,weights,ids,*route,False,topk,int(c['MODE']),c,is_bottom=False,selected_m_key=c.get('selected_m_key'),**flags)
    rq,rs,shared=pair_quant_shared_down(first.view(m*8,n),shared_up,down,downs,x,shared_gate)
    c=configs[1]
    moec.invoke_fused_moe_kernel_marlin(rq,w2.view(torch.int8),second,rs,prepared.w2_scale,None,weights,ids,*route,True,topk,int(c['MODE']),c,is_bottom=True,selected_m_key=c.get('selected_m_key'),**flags)
    moe_sum_shared[(8,m)](second,shared,out,256,num_warps=4)
    return out
