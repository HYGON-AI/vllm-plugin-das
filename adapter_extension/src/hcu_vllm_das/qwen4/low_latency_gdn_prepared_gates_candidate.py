# SPDX-License-Identifier: Apache-2.0
"""Independent dense input quantization and BF16 BA projection in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def quant_ba_prepared(X,W,Q,S,BA,AL,DB,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,BN:tl.constexpr):
    group=tl.program_id(0);k=tl.arange(0,2048)
    if group<M:
        x=tl.load(X+group*SX+k).to(tl.float32)
        amax=tl.max(tl.abs(x),0)
        inv=tl.where(amax==0.,0.,tl.div_rn(127.,amax))
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[x*inv],dtype=tl.float32,is_pure=True,pack=1)
        q=tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8)
        tl.store(Q+group*2048+k,q);tl.store(S+group,tl.div_rn(amax,127.))
    else:
        n=(group-M)*BN+tl.arange(0,BN)
        w=tl.load(W+n[:,None]*2048+k[None,:],n[:,None]<N,0).to(tl.float32)
        for token in tl.static_range(M):
            x=tl.load(X+token*SX+k).to(tl.float32)
            value=tl.sum(w*x[None,:],1)
            rounded = value.to(tl.bfloat16).to(tl.float32)
            if tl.program_id(0)-M < 32:
                transformed = tl.sigmoid(rounded)
            else:
                h = n-32
                neg_a = -tl.exp(tl.load(AL+h).to(tl.float32))
                bias = tl.load(DB+h).to(tl.float32)
                v = rounded+bias
                transformed = tl.exp(neg_a*tl.where(v<=20.,tl.log(1.+tl.exp(v)),v))
            tl.store(BA+token*N+n,transformed,n<N)


def project(x,w,alog,bias,*,resources=None):
    m=x.shape[0];n=w.shape[0]
    assert x.shape==(m,2048) and m==3 and w.shape==(64,2048)
    assert x.dtype==w.dtype==torch.bfloat16 and x.stride(1)==1 and w.is_contiguous()
    assert alog.shape==bias.shape==(32,) and alog.dtype==torch.float32 and bias.dtype in (torch.float32,torch.bfloat16)
    q=torch.empty((m,2048),device=x.device,dtype=torch.int8)
    scale=torch.empty((m,1),device=x.device,dtype=torch.float32)
    ba=torch.empty((m,n),device=x.device,dtype=torch.float32)
    kernel=quant_ba_prepared[(m+n,)](x,w,q,scale,ba,alog,bias,m,n,x.stride(0),1,num_warps=4,enable_fp_fusion=True)
    if resources is not None:resources.update(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    return q,scale,ba


@triton.jit
def gdn_prepared_update(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    out,
    sum_sq,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_out = out + (bos * HV + i_hv) * V + o_v
    p_sum_sq = sum_sq + (bos * HV + i_hv) * NV + i_v
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    p_src = state_indices + i_n * stride_indices_row + accepted - 1
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(p_src, mask=has_src, other=0).to(tl.int64)
    if src <= 0:
        for t in range(num_tokens):
            tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
            tl.store(p_sum_sq + t * HV * NV, 0.0)
        return

    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    for t in range(num_tokens):
        row = bos + t
        p_qkv = mixed_qkv + row * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(p_qkv + (H + i_h) * K + o_k).to(tl.float32)
        b_v = tl.load(p_qkv + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        decay = tl.load(a + row * stride_a_row + i_hv)
        beta = tl.load(b + row * stride_b_row + i_hv)

        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= decay
        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
        b_h += b_v[:, None] * b_k[None, :]
        # Rounded like the unfused path, whose recurrent kernel stores it first.
        b_o = tl.sum(b_h * b_q[None, :], 1).to(out.dtype.element_ty)
        tl.store(p_out + t * HV * V, b_o)
        b_o = b_o.to(tl.float32)
        tl.store(p_sum_sq + t * HV * NV, tl.sum(b_o * b_o))

        dst = tl.load(state_indices + i_n * stride_indices_row + t).to(tl.int64)
        if dst > 0:
            p_dst = state + dst * stride_state_slot + p_state
            tl.store(p_dst, b_h.to(state.dtype.element_ty))

def fused_projection_core(x,layer,metadata,w,ws):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import _gdn_mtp_gated_rmsnorm_kernel
    from .low_latency_qkv_conv_candidate import project as qkv_conv
    conv=layer.kv_cache[0]
    if not is_conv_state_dim_first():conv=conv.transpose(-1,-2)
    q,scale,ba=project(x,layer.in_proj_ba.weight,layer.A_log,layer.dt_bias)
    mixed=qkv_conv(q,w,scale,ws,conv,layer.conv1d.weight.view(8192,4),metadata.spec_state_indices_tensor[:,0],metadata.num_accepted_tokens)
    b=ba[:,:32];a=ba[:,32:];out=x.new_empty((3,32,128));ss=torch.empty((3,32,4),device=x.device,dtype=torch.float32);state=layer.kv_cache[1]
    ids=metadata.spec_state_indices_tensor;cu=metadata.spec_query_start_loc;ac=metadata.num_accepted_tokens
    gdn_prepared_update[(4,1,32)](mixed,b,a,layer.A_log,layer.dt_bias,state,ids,cu,ac,out,ss,mixed.stride(0),b.stride(0),a.stride(0),state.stride(0),ids.stride(0),ids.shape[1],128**-.5,H=16,HV=32,K=128,V=128,BV=32,num_warps=4)
    gate=mixed[:,8192:].view(3,32,128)
    _gdn_mtp_gated_rmsnorm_kernel[(1,32,3)](out,ss,gate,layer.norm.weight,cu,gate.stride(0),layer.layer_norm_epsilon,HV=32,V=128,NV=4,SIGMOID_GATE=layer.norm.activation=='sigmoid',num_warps=2)
    return out
