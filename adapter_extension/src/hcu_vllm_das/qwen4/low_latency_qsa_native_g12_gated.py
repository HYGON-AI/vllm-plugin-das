# SPDX-License-Identifier: Apache-2.0
"""Opt-in native sparse GQA G12 with fused unpadding and output gate.

Keeps only a per-device constant scale=1; no KV-derived persistent cache.
"""
import os
import torch
import triton
import triton.language as tl

_unit_scales = {}


def unit_scale(device):
    device = torch.device(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    key = (device.type, index)
    if key not in _unit_scales:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Initialize G12 unit scale before graph capture")
        _unit_scales[key] = torch.ones(1, device=device, dtype=torch.float32)
    return _unit_scales[key]


@triton.jit
def _g12_pad_query(Q, P, ROWS: tl.constexpr, KV_HEADS: tl.constexpr,
                   DIM: tl.constexpr, QR: tl.constexpr, QH: tl.constexpr,
                   QD: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total: tl.constexpr = ROWS * KV_HEADS * 12 * DIM
    d = x % DIM
    h = x // DIM % 12
    kv = x // (DIM * 12) % KV_HEADS
    row = x // (DIM * 12 * KV_HEADS)
    value = tl.load(Q + row * QR + (kv * 8 + h) * QH + d * QD,
                    mask=(x < total) & (h < 8), other=0)
    tl.store(P + x, value, mask=x < total)


@triton.jit
def _g12_unpad_gate(P,G,O,ROWS:tl.constexpr,KV:tl.constexpr,D:tl.constexpr,
                   GR:tl.constexpr,GH:tl.constexpr,GD:tl.constexpr,
                   OR:tl.constexpr,OH:tl.constexpr,OD:tl.constexpr,B:tl.constexpr):
 x=tl.program_id(0)*B+tl.arange(0,B)
 mask=x<ROWS*KV*8*D
 d=x%D
 head=x//D%(KV*8)
 row=x//(D*KV*8)
 ph=head//8*12+head%8
 value=tl.load(P+(row*KV*12+ph)*D+d,mask,other=0).to(tl.float32)
 gate=tl.load(G+row*GR+head*GH+d*GD,mask,other=0).to(tl.float32)
 tl.store(O+row*OR+head*OH+d*OD,value*tl.sigmoid(gate),mask)


def _launch(q,k,v,indices,table,requests,gate,out,barrier=False):
 from flash_attn import sparse_gqa_paged_attn_fp8_func
 rows,heads,dim=q.shape
 kv=k.shape[2]
 assert heads==kv*8 and dim==256 and gate.shape==out.shape==q.shape
 assert q.dtype==gate.dtype==out.dtype==torch.bfloat16
 padded=torch.empty((rows,kv*12,dim),device=q.device,dtype=q.dtype)
 result=torch.empty_like(padded)
 scale=unit_scale(q.device)
 _g12_pad_query[(triton.cdiv(padded.numel(),1024),)](q,padded,rows,kv,dim,*q.stride(),BLOCK=1024,num_warps=4)
 sparse_gqa_paged_attn_fp8_func(padded,k,v,indices,table,requests,out=result,
   k_scale=scale,v_scale=scale,kv_cache_dtype='fp8_e4m3')
 _g12_unpad_gate[(triton.cdiv(out.numel(),1024),)](result,gate,out,rows,kv,dim,
   *gate.stride(),*out.stride(),B=1024,num_warps=4)
 return out

_calls = {}
_fallbacks = {}

def try_launch(q,k,v,indices,table,requests,out,gate):
    m=q.shape[0]
    supported=(
        os.getenv('HCU_QWEN4_QSA_G12_GATE_FUSED','0')=='1'
        and q.ndim==out.ndim==gate.ndim==3 and 1024<=m<=16384
        and q.shape==out.shape==gate.shape and tuple(q.shape[1:])==(16,256)
        and q.dtype==out.dtype==gate.dtype==torch.bfloat16
        and q.is_cuda and q.device==out.device==gate.device==k.device==v.device
        and k.dtype==v.dtype==torch.float8_e4m3fn
        and k.ndim==v.ndim==4 and k.shape==v.shape and tuple(k.shape[2:])==(2,256)
        and q.stride(-1)==out.stride(-1)==gate.stride(-1)==1
        and all(t.is_cuda and t.device==q.device and t.dtype==torch.int32 for t in (indices,table,requests))
        and torch.cuda.get_device_properties(q.device).gcnArchName.split(':',1)[0]=='gfx938'
    )
    if not supported:
        _fallbacks[str(m)]=_fallbacks.get(str(m),0)+1
        return None
    result=_launch(q,k,v,indices,table,requests,gate,out)
    _calls[str(m)]=_calls.get(str(m),0)+1
    return result

def initialize(device):
    unit_scale(device)

def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_QSA_G12_GATE_FUSED','0')=='1',
                calls=dict(_calls),fallbacks=dict(_fallbacks),
                persistent_kv_cache_bytes=0,scale_devices=len(_unit_scales))
