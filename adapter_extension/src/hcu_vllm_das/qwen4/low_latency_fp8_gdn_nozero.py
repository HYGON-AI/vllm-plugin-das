"""Opt-in GDN epilogue: retain native update and clear padded rows in norm."""
import torch
import triton
import triton.language as tl
import importlib

_native=importlib.import_module('vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp')


def supported(layer, mixed, a, b, metadata):
    """Limit the allocation shortcut to the qualified FP8 fused-QKV path."""
    m = mixed.shape[0] if mixed.ndim == 2 else 0
    state = layer.kv_cache[1]
    indices = metadata.spec_state_indices_tensor
    starts = metadata.spec_query_start_loc
    accepted = metadata.num_accepted_tokens
    if indices is None or starts is None or accepted is None:
        return False
    checks = (
        m in (3, 4) and mixed.shape == (m, 12288)
        and mixed.dtype == torch.bfloat16 and mixed.stride(1) == 1
        and a.shape == b.shape == (m, 32)
        and a.dtype == b.dtype == torch.bfloat16
        and a.stride(1) == b.stride(1) == 1
        and state.ndim == 4 and state.shape[1:] == (32, 128, 128)
        and state.dtype == torch.float32
        and state.stride()[1:] == (16384, 128, 1)
        and state.stride(0) >= 32 * 128 * 128
        and layer.A_log.shape == layer.dt_bias.shape == (32,)
        and layer.A_log.dtype == torch.float32
        and layer.dt_bias.dtype == torch.bfloat16
        and layer.A_log.is_contiguous() and layer.dt_bias.is_contiguous()
        and layer.norm.weight.shape == (128,)
        and layer.norm.weight.dtype == torch.bfloat16
        and layer.norm.weight.is_contiguous()
        and layer.norm.activation == 'sigmoid'
        and metadata.num_spec_decodes == 1 and metadata.num_decodes == 0
        and indices.shape == (1, m) and indices.dtype == torch.int32
        and indices.is_contiguous()
        and starts.shape == (2,) and starts.dtype == torch.int32
        and starts.is_contiguous()
        and accepted.shape == (1,) and accepted.dtype == torch.int32
        and accepted.is_contiguous()
    )
    return checks and all(t.device == mixed.device for t in (
        a, b, state, indices, starts, accepted,
        layer.A_log, layer.dt_bias, layer.norm.weight))


@triton.jit
def _norm_clear_tail(out,sum_sq,z,norm_weight,cu_seqlens,stride_z_row,eps,
                     HV:tl.constexpr,V:tl.constexpr,NV:tl.constexpr,
                     SIGMOID_GATE:tl.constexpr,M:tl.constexpr):
    i_n,i_hv,t=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    bos=tl.load(cu_seqlens+i_n).to(tl.int64)
    row=bos+t
    o_v=tl.arange(0,V)
    p_out=out+(row*HV+i_hv)*V+o_v
    if t>=tl.load(cu_seqlens+i_n+1).to(tl.int64)-bos:
        # FULL graph replay may have fewer actual tokens than its captured M.
        # The original output allocation initialized these skipped rows to zero.
        if row<M:
            tl.store(p_out,tl.full((V,),0.0,tl.float32))
        return
    b_o=tl.load(p_out).to(tl.float32)
    p_sum_sq=sum_sq+(row*HV+i_hv)*NV+tl.arange(0,NV)
    rstd=tl.rsqrt(tl.sum(tl.load(p_sum_sq))/V+eps)
    b_z=tl.load(z+row*stride_z_row+i_hv*V+o_v).to(tl.float32)
    if SIGMOID_GATE:
        gate=tl.sigmoid(b_z)
    else:
        gate=b_z*tl.sigmoid(b_z)
    w=tl.load(norm_weight+o_v).to(tl.float32)
    tl.store(p_out,(b_o*rstd*w*gate).to(out.dtype.element_ty))


def decode(mixed_qkv,a,b,A_log,dt_bias,state_indices,cu_seqlens,
           num_accepted_tokens,state,output_gate,norm_weight,out,
           scale,norm_eps,output_gate_activation):
    native=_native
    m,hv,v=out.shape;k=state.shape[-1]
    h=(mixed_qkv.shape[-1]-hv*v)//(2*k)
    assert m in (3,4) and (hv,v,k,h)==(32,128,128,16)
    assert state_indices.shape==(1,m) and cu_seqlens.shape==(2,)
    assert num_accepted_tokens.shape==(1,) and num_accepted_tokens.is_contiguous()
    assert out.dtype==torch.bfloat16 and out.is_contiguous()
    assert mixed_qkv.shape==(m,8192) and mixed_qkv.stride(1)==1
    assert a.shape==b.shape==(m,hv) and a.stride(1)==b.stride(1)==1
    assert output_gate.shape==out.shape and output_gate.stride(1)==v and output_gate.stride(2)==1
    assert norm_weight.is_contiguous() and norm_weight.numel()==v
    assert state.stride(1)==v*k and state.stride(2)==k and state.stride(3)==1
    assert output_gate_activation in ('silu','sigmoid')
    heads=hv;cus=native.num_compute_units(out.device.index)
    bv=32 if heads<cus else 64 if heads<=4*cus else v
    sums=torch.empty((m,hv,v//bv),device=out.device,dtype=torch.float32)
    native._gdn_mtp_update_kernel[(v//bv,1,hv)](
        mixed_qkv,b,a,A_log,dt_bias,state,state_indices,cu_seqlens,
        num_accepted_tokens,out,sums,mixed_qkv.stride(0),b.stride(0),a.stride(0),
        state.stride(0),state_indices.stride(0),state_indices.shape[1],scale,
        H=h,HV=hv,K=k,V=v,BV=bv,num_warps=4)
    _norm_clear_tail[(1,hv,m)](out,sums,output_gate,norm_weight,cu_seqlens,
        output_gate.stride(0),norm_eps,HV=hv,V=v,NV=v//bv,
        SIGMOID_GATE=output_gate_activation=='sigmoid',M=m,num_warps=2)
    return out
