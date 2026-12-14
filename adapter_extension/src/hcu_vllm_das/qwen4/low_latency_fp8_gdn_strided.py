# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""FP8 multi-request decode with native GDN arithmetic and strided inputs.

The recurrent kernel retains the native fused_sigmoid_gating implementation's
operations, tile sizes, and state mapping. Only projection row addressing changes;
the caller owns and clears output storage. Native convolution and gated RMS norm
are retained, and the multi-request fused GDN kernel is not enabled.
"""
import os
import torch

from vllm.triton_utils import tl, triton


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_CONTINUOUS_BATCHING": lambda args: args["ssm_state_indices"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T"])
def _strided_gdn_update_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,  # num of sequences
    T: tl.int64,  # num of tokens
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,  # whether to use initial state
    INPLACE_FINAL_STATE: tl.constexpr,  # whether to store final state inplace
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int64),
            tl.load(cu_seqlens + i_n + 1).to(tl.int64),
        )
        all = T
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T
        all = B * T

    if T == 0:
        # no tokens to process for this sequence
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * SQ + i_h * K + o_k
    p_k = k + bos * SK + i_h * K + o_k
    p_v = v + bos * SV + i_hv * V + o_v

    p_A_log = A_log + i_hv
    if not IS_KDA:
        p_a = a + bos * SA + i_hv
        p_dt_bias = dt_bias + i_hv
    else:
        p_a = a + (bos * HV + i_hv) * K + o_k
        p_dt_bias = dt_bias + i_hv * K + o_k

    p_b = b + bos * SB + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if IS_CONTINUOUS_BATCHING:
            if IS_SPEC_DECODING:
                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
            else:
                i_t = 0
            # Load state index and check for invalid entries
            state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(
                tl.int64
            )
            # Skip if state index is invalid (NULL_BLOCK_ID=0)
            if state_idx <= 0:
                return
            p_h0 = h0 + state_idx * stride_init_state_token
        else:
            p_h0 = h0 + bos * HV * V * K
        p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        # If the model is loaded in fp16, without the .float() here, A might be -inf
        x = tl.load(p_a).to(tl.float32) + tl.load(p_dt_bias).to(tl.float32)
        softplus_x = tl.where(
            beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
        )
        b_g = -tl.exp(tl.load(p_A_log).to(tl.float32)) * softplus_x

        # compute beta_output = sigmoid(b)
        b_beta = tl.sigmoid(b_b.to(tl.float32))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        # [BV, BK]
        if not IS_KDA:
            b_h *= tl.exp(b_g)
        else:
            b_h *= tl.exp(b_g[None, :])
        # [BV]
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= b_beta
        # [BV, BK]
        b_h += b_v[:, None] * b_k[None, :]
        # [BV]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        # keep the states for multi-query tokens
        if INPLACE_FINAL_STATE:
            # Load state index and check for invalid entries
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            # Only store if state index is valid (not NULL_BLOCK_ID=0)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            p_ht = ht + (bos + i_t) * stride_final_state_token
            p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        # Update pointers for next timestep
        p_q += SQ
        p_k += SK
        p_o += HV * V
        p_v += SV
        p_b += SB
        p_a += SA



_tuned_calls = {}


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_MULTI_GDN_TUNED', '0') == '1',
                calls=dict(_tuned_calls), request_range=[8, 128],
                state_dtype='float32', extra_persistent_gpu_bytes=0,
                scope='Python launch dispatch counts; native recurrent arithmetic unchanged')


def update(mixed, a, b, A_log, dt_bias, state, indices, starts, accepted, out):
    m=mixed.shape[0];n=starts.numel()-1
    assert mixed.shape==(m,8192) and mixed.dtype==torch.bfloat16 and mixed.stride(1)==1
    assert a.shape==b.shape==(m,32) and a.stride(1)==b.stride(1)==1
    assert a.dtype==b.dtype==torch.bfloat16
    assert state.shape[1:]==(32,128,128) and state.dtype==torch.float32
    assert state.stride()[1:]==(16384,128,1)
    assert indices.ndim==2 and indices.shape[0]==n and indices.stride(1)==1
    assert starts.is_contiguous() and accepted.numel()==n and accepted.is_contiguous()
    assert out.shape==(m,32,128) and out.dtype==torch.bfloat16 and out.is_contiguous()
    q=mixed[:,:2048];k=mixed[:,2048:4096];v=mixed[:,4096:]
    tuned = (os.getenv('HCU_QWEN4_FP8_MULTI_GDN_TUNED', '0') == '1'
             and 8 <= n <= 128)
    if tuned:
        key = f'{n}:{m}'
        _tuned_calls[key] = _tuned_calls.get(key, 0) + 1
    _strided_gdn_update_kernel[(1,4,n*32)](
        A_log=A_log,a=a,b=b,dt_bias=dt_bias,beta=1.,threshold=20.,q=q,k=k,v=v,o=out,
        h0=state,ht=state,cu_seqlens=starts,ssm_state_indices=indices,num_accepted_tokens=accepted,
        scale=128**-.5,N=n,T=m,B=1,H=16,HV=32,K=128,V=128,BK=128,BV=32,
        stride_init_state_token=state.stride(0),stride_final_state_token=state.stride(0),
        stride_indices_seq=indices.stride(0),stride_indices_tok=1,
        SQ=mixed.stride(0),SK=mixed.stride(0),SV=mixed.stride(0),SA=a.stride(0),SB=b.stride(0),
        INPLACE_FINAL_STATE=True,USE_QK_L2NORM_IN_KERNEL=True,IS_KDA=False,
        num_warps=2 if tuned else 4,num_stages=1 if tuned else 3)
    return out


def decode(layer, mixed, ba, out, metadata):
    """Return False for native fallbacks; preserve single-request fused decode."""
    if metadata is None:
        return False
    m = metadata.num_actual_tokens
    n = metadata.num_spec_decodes
    indices = metadata.spec_state_indices_tensor
    starts = metadata.spec_query_start_loc
    accepted = metadata.num_accepted_tokens
    state = layer.kv_cache[1]
    max_requests = 128 if os.getenv('HCU_QWEN4_FP8_MULTI_GDN_TUNED', '0') == '1' else 64
    if not (
        metadata.num_prefills == metadata.num_decodes == 0
        and metadata.spec_sequence_masks is not None
        and 2 <= n <= max_requests and 1 <= m <= 4 * max_requests
        and layer.tp_size == 1 and not layer.gqa_interleaved_layout
        and layer.gdn_decode_kernel == 'cuda'
        and layer.num_k_heads == 16 and layer.num_v_heads == 32
        and layer.head_k_dim == layer.head_v_dim == 128
        and mixed.ndim == 2 and mixed.shape[0] >= m and mixed.shape[1] == 12288
        and mixed.dtype == torch.bfloat16 and mixed.stride(1) == 1
        and ba.shape == (mixed.shape[0], 64) and ba.dtype == torch.bfloat16
        and ba.stride(1) == 1
        and out.shape == (mixed.shape[0], 32, 128)
        and out.dtype == torch.bfloat16 and out.is_contiguous()
        and state.ndim == 4 and state.shape[1:] == (32, 128, 128)
        and state.dtype == torch.float32 and state.stride()[1:] == (16384, 128, 1)
        and indices is not None and indices.ndim == 2 and indices.shape[0] >= n
        and 1 <= indices.shape[1] <= 4 and indices.dtype == torch.int32
        and indices.stride(1) == 1
        and starts is not None and starts.ndim == 1 and starts.numel() >= n + 1
        and starts.dtype == torch.int32 and starts.is_contiguous()
        and accepted is not None and accepted.ndim == 1 and accepted.numel() >= n
        and accepted.dtype == torch.int32 and accepted.is_contiguous()
        and layer.A_log.shape == layer.dt_bias.shape == (32,)
        and layer.A_log.dtype == torch.float32 and layer.A_log.is_contiguous()
        and layer.dt_bias.dtype == torch.bfloat16 and layer.dt_bias.is_contiguous()
        and layer.conv1d.weight.shape == (8192, 1, 4)
        and layer.conv1d.weight.dtype == torch.bfloat16
        and layer.conv1d.weight.is_contiguous() and layer.conv1d.bias is None
        and layer.activation in ('silu', 'swish')
        and layer.norm.weight.shape == (128,) and layer.norm.weight.dtype == torch.bfloat16
        and layer.norm.bias is None and layer.norm.norm_before_gate
        and layer.norm.activation == 'sigmoid'
    ):
        return False
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    conv = layer.kv_cache[0]
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    if not (conv.ndim == 3 and conv.shape[1] == 8192
            and conv.shape[2] >= indices.shape[1] + 2
            and conv.dtype == torch.bfloat16):
        return False
    b, a = layer.split_ba(ba[:m])
    qkv = causal_conv1d_update(
        mixed[:m, :8192], conv, layer.conv1d.weight.view(8192, 4),
        layer.conv1d.bias, layer.activation,
        conv_state_indices=indices[:n, 0], num_accepted_tokens=accepted[:n],
        query_start_loc=starts[:n + 1], max_query_len=indices.shape[1],
        validate_data=False,
    )
    update(qkv, a, b, layer.A_log, layer.dt_bias, state,
           indices[:n], starts[:n + 1], accepted[:n], out[:m])
    gate = mixed[:m, 8192:].view(m, 32, 128)
    layer._rms_norm_gated_cuda(out[:m], gate, out[:m])
    return True
