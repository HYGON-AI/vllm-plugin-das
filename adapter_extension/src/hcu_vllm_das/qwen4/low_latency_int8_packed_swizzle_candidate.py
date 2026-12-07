# SPDX-License-Identifier: Apache-2.0
"""Component candidates using exact packed INT8 dot products on gfx938."""
import torch
import triton
import triton.language as tl


def serving_packed_enabled(moe_config):
    import os
    if os.getenv('HCU_QWEN4_PACKED_INT8_MOE','0')!='1':
        return False
    from vllm.config import get_current_vllm_config_or_none
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    context=get_current_vllm_config_or_none()
    if context is None or not isinstance(context.quant_config,SlimQuantW8A8Config):
        return False
    architectures=getattr(context.model_config.hf_config,'architectures',None) or []
    if 'Qwen4ExpForConditionalGeneration' not in architectures:
        return False
    p=moe_config.moe_parallel_config
    return (
        torch.cuda.get_device_properties().gcnArchName.split(':',1)[0]=='gfx938'
        and all(getattr(p,key,None)==1 for key in ('tp_size','dp_size','ep_size','pcp_size'))
        and not any(getattr(p,key,False) for key in ('use_ep','enable_eplb','is_sequence_parallel','use_passthrough_all2all'))
        and moe_config.in_dtype==torch.bfloat16
        and moe_config.num_experts==moe_config.num_local_experts==256
        and moe_config.hidden_dim==2048
        and moe_config.intermediate_size_per_partition==512
        and moe_config.experts_per_token==8
    )


@triton.jit
def _dot4(a, b):
    return tl.inline_asm_elementwise(
        'v_dot4_i32_i8 $0, $1, $2, $3', constraints='=v,v,v,v',
        args=[a, b, tl.full(a.shape, 0, tl.int32)],
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def packed_dense(Q, W, QS, WS, Y, N:tl.constexpr, K:tl.constexpr,
                 M:tl.constexpr, BN:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,K//4)
    w=tl.load(W+n[:,None]*(K//4)+k[None,:],n[:,None]<N,0)
    ws=tl.load(WS+n,n<N,0)
    for m in tl.static_range(M):
        q=tl.load(Q+m*(K//4)+k)
        acc=tl.sum(_dot4(w,q[None,:]),axis=1).to(tl.float32)
        sx=tl.load(QS+m)
        tl.store(Y+m*N+n,(acc*sx)*ws,n<N)


@triton.jit
def packed_gate_route_swizzle(Q, QS, W, WS, IDS, OUT, BN:tl.constexpr, M:tl.constexpr, SWIZZLE:tl.constexpr):
    route=tl.program_id(1)
    if SWIZZLE:
        # Visit the same top-k slot of adjacent tokens before the next slot.
        # Does not assume expert ids or change output/routing semantics.
        route=(route % M)*8+(route//M)
    token=route//8
    expert=tl.load(IDS+route)
    valid=(expert>=0)&(expert<256)
    expert=tl.where(valid,expert,0).to(tl.int32)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,512)
    w=tl.load(W+expert*(1024*512)+n[:,None]*512+k[None,:],valid,0)
    q=tl.load(Q+token*512+k)
    acc=tl.sum(_dot4(w,q[None,:]),axis=1).to(tl.float32)
    sx=tl.load(QS+token)
    ws=tl.load(WS+expert*1024+n,valid,0)
    tl.store(OUT+route*1024+n,(acc*sx)*ws)


@triton.jit
def packed_down_route_swizzle(Q, QS, W, WS, IDS, TW, OUT, BN:tl.constexpr, M:tl.constexpr, SWIZZLE:tl.constexpr):
    route=tl.program_id(1)
    if SWIZZLE:
        # Visit the same top-k slot of adjacent tokens before the next slot.
        # Does not assume expert ids or change output/routing semantics.
        route=(route % M)*8+(route//M)
    expert=tl.load(IDS+route)
    valid=(expert>=0)&(expert<256)
    expert=tl.where(valid,expert,0).to(tl.int32)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,128)
    w=tl.load(W+expert*(2048*128)+n[:,None]*128+k[None,:],valid,0)
    q=tl.load(Q+route*128+k)
    acc=tl.sum(_dot4(w,q[None,:]),axis=1).to(tl.float32)
    sx=tl.load(QS+route)
    ws=tl.load(WS+expert*2048+n,valid,0)
    tw=tl.load(TW+route)
    tl.store(OUT+route*2048+n,((acc*sx)*ws)*tw)


@triton.jit
def packed_down_sum(Q, QS, W, WS, IDS, TW, OUT, BN:tl.constexpr):
    token=tl.program_id(1)
    r=tl.arange(0,8)
    routes=token*8+r
    experts=tl.load(IDS+routes)
    valid=(experts>=0)&(experts<256)
    experts=tl.where(valid,experts,0).to(tl.int32)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    k=tl.arange(0,128)
    w=tl.load(W+experts[:,None,None]*(2048*128)+n[None,:,None]*128+k[None,None,:],valid[:,None,None],0)
    q=tl.load(Q+routes[:,None]*128+k[None,:])
    acc=tl.sum(_dot4(w,q[:,None,:]),axis=2).to(tl.float32)
    sx=tl.load(QS+routes)
    ws=tl.load(WS+experts[:,None]*2048+n[None,:],valid[:,None],0)
    tw=tl.load(TW+routes)
    # Preserve the BF16 boundary before Core's top-k sum.
    route_output=(((acc*sx[:,None])*ws)*tw[:,None]).to(tl.bfloat16).to(tl.float32)
    result=tl.sum(route_output,axis=0)
    tl.store(OUT+token*2048+n,result)


def supports_packed_int8_moe(x,w1,w2,s1,s2,weights,ids):
    m=x.shape[0] if x.ndim==2 else 0
    return (
        m in (1,2,3,4) and x.shape==(m,2048)
        and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
        and w1.shape==(256,1024,2048) and w2.shape==(256,2048,512)
        and w1.dtype==w2.dtype==torch.int8
        and s1.shape==(256,1024,1) and s2.shape==(256,2048,1)
        and s1.dtype==s2.dtype==weights.dtype==torch.float32
        and ids.shape==weights.shape==(m,8)
        and ids.dtype in (torch.int32,torch.int64)
        and all(t.device==x.device and t.is_contiguous() for t in (w1,w2,s1,s2,weights,ids))
    )


def packed_int8_moe(x,w1,w2,s1,s2,weights,ids,output=None,*,gate_bn=8,down_bn=None,fused_sum=None,gate_warps=4,down_warps=4,fused_activation=None,swizzle=True):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.int8_utils import per_token_quant_int8
    if not supports_packed_int8_moe(x,w1,w2,s1,s2,weights,ids):
        raise ValueError('Unsupported packed Qwen4 W8A8 expert tensors')
    m=x.shape[0]
    if down_bn is None:
        down_bn=8 if m<=2 else 16
    if fused_sum is None:
        fused_sum=m<=2
    if output is None:
        output=torch.empty_like(x)
    if output.shape!=x.shape or output.dtype!=x.dtype or output.device!=x.device or not output.is_contiguous():
        raise ValueError('Unsupported packed Qwen4 W8A8 output')
    q,qs=per_token_quant_int8(x)
    first=torch.empty((m*8,1024),device=x.device,dtype=x.dtype)
    packed_gate_route_swizzle[(1024//gate_bn,m*8)](q.view(torch.int32),qs,w1.view(torch.int32),s1,ids,first,gate_bn,m,swizzle,num_warps=gate_warps)
    if fused_activation is None:
        import os
        fused_activation=os.getenv('HCU_QWEN4_FUSED_INT8_ACTIVATION','0')=='1'
    if fused_activation:
        from .low_latency_w8a8_fused import fused_silu_quant
        bq,bs=fused_silu_quant(first)
    else:
        activated=torch.empty((m*8,512),device=x.device,dtype=x.dtype)
        torch.ops._C.silu_and_mul(activated,first)
        bq,bs=per_token_quant_int8(activated)
    if fused_sum:
        packed_down_sum[(2048//down_bn,m)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,output,down_bn,num_warps=down_warps)
    else:
        second=torch.empty((m,8,2048),device=x.device,dtype=x.dtype)
        packed_down_route_swizzle[(2048//down_bn,m*8)](bq.view(torch.int32),bs,w2.view(torch.int32),s2,ids,weights,second,down_bn,m,swizzle,num_warps=down_warps)
        ops.moe_sum(second,output)
    return output
