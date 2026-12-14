# SPDX-License-Identifier: Apache-2.0 AND MIT
# Derived from the installed vLLM/FLA chunk_o; original Songlin Yang / Yu Zhang notices apply.
"""Isolated gfx938 GDN output candidate. Import does not patch serving modules."""
import importlib
import os
import torch
from vllm.triton_utils import triton, tl
from vllm.third_party.flash_linear_attention.ops.op import exp
_om=importlib.import_module('vllm.third_party.flash_linear_attention.ops.chunk_o')
_native=_om.chunk_fwd_o
POLICY=dict(BK=64,BV=128,num_warps=4,num_stages=1,order='head_first')
COUNTS={'candidate':0,'fallback':0}

@triton.jit(do_not_specialize=['T'])
def chunk_o_head_first_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = (
        tl.program_id(0),
        tl.program_id(2).to(tl.int64),
        tl.program_id(1).to(tl.int64),
    )
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + o_t[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        # [BT, BK]
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = g + o_t * H
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_o = o + o_t[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :])

def supported(q,k,v,h,g,cu,ci,chunk_size,out):
    t=q.shape[1] if q.ndim==4 else 0
    tensors=(q,k,v,h,g,cu,ci)
    return (
        q.ndim==k.ndim==v.ndim==4 and q.shape==k.shape and q.shape==(1,t,16,128)
        and 512<t<=16384 and v.shape==(1,t,32,128)
        and q.dtype==k.dtype==v.dtype==h.dtype==torch.bfloat16 and q.is_cuda
        and g is not None and g.shape==(1,t,32) and g.dtype==torch.float32
        and chunk_size==64 and cu is not None and cu.ndim==1 and cu.numel()>=2
        and ci is not None and ci.ndim==2 and ci.shape[1]==2 and ci.shape[0]>0
        and cu.dtype in (torch.int32,torch.int64) and ci.dtype in (torch.int32,torch.int64)
        and h.shape==(1,ci.shape[0],32,128,128)
        and all(x.device==q.device and x.is_contiguous() for x in tensors)
        and (out is None or (out.ndim==1 and out.is_contiguous() and out.device==q.device
             and out.dtype==q.dtype and out.numel()>=v.numel()))
    )

def launch_output(q,k,v,h,g,scale,cu_seqlens,chunk_indices,out,policy=None):
    p=POLICY if policy is None else policy
    order=p['order'];cfg={k:v for k,v in p.items() if k!='order'}
    grid=(triton.cdiv(128,p['BV']),32,chunk_indices.shape[0]) if order=='head_first' else (triton.cdiv(128,p['BV']),chunk_indices.shape[0],32)
    kernel=chunk_o_head_first_kernel if order=='head_first' else _om.chunk_fwd_kernel_o.fn.fn
    return kernel[grid](q,k,v,h,g,out,cu_seqlens,chunk_indices,128**-.5 if scale is None else scale,
        T=q.shape[1],H=32,Hg=16,K=128,V=128,BT=64,USE_G=True,IS_VARLEN=True,**cfg)

def prefill_output(q,k,v,h,g=None,scale=None,cu_seqlens=None,chunk_indices=None,chunk_size=64,core_attn_out=None):
    if not supported(q,k,v,h,g,cu_seqlens,chunk_indices,chunk_size,core_attn_out):
        COUNTS['fallback']+=1
        return _native(q,k,v,h,g,scale,cu_seqlens,chunk_indices,chunk_size,core_attn_out)
    o=torch.empty_like(v) if core_attn_out is None else core_attn_out[:v.numel()].view(v.shape)
    launch_output(q,k,v,h,g,scale,cu_seqlens,chunk_indices,o)
    COUNTS['candidate']+=1
    return o

def audit():
    return dict(policy=dict(POLICY),calls=dict(COUNTS),supported_T=[513,16384],state_dtype='unchanged BF16 chunk / FP32 recurrent',extra_persistent_gpu_bytes=0)

def enable():
    """Explicit opt-in hook for an isolated integration-gate worker, before capture."""
    if os.getenv('HCU_QWEN4_GDN_OUTPUT_CORE','0')!='1':
        return False
    if not torch.version.hip or not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx938'):
        return False
    chunk=importlib.import_module('vllm.third_party.flash_linear_attention.ops.chunk')
    if getattr(chunk.chunk_fwd_o,'_gdn_output_core_candidate',False):
        return True
    prefill_output._gdn_output_core_candidate=True
    prefill_output._hcu_qwen4_fp8_prefill_gdn=True
    chunk.chunk_fwd_o=prefill_output
    return True
