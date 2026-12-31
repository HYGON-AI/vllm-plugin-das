# SPDX-License-Identifier: MIT
"""TP1 HY4.1 D only. The custom op owns the in-place Q update."""
import torch
from .hy41_rope_kernel import hy41_mrope_
_seen = set()
def _observe(name):
    if name not in _seen:
        _seen.add(name)
        print("HY41_KERNEL_ACTIVE", name, flush=True)
from .hy41_gate import hy41_gate_qdq

@torch.library.custom_op("hy41_d4::rotary", mutates_args={"q","out_k"}, device_types="cuda")
def rotary(pos: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
           table: torch.Tensor, out_k: torch.Tensor) -> None:
    _observe("rotary")
    n,h,_=q.shape
    block,warps=(4,1) if n<=8 else ((64,4) if h==64 and n>=78 else (8,1))
    hy41_mrope_(pos, q[...,192:], k, table, out_k, block=block, warps=warps)

@rotary.register_fake
def _(pos,q,k,table,out_k):
    return None

@torch.library.custom_op("hy41_d4::gate", mutates_args=(),device_types="cuda")
def gate(x:torch.Tensor,g:torch.Tensor)->torch.Tensor:
    _observe("gate")
    blk,w=(2048,4) if x.shape[0]>=72 else (1024,2)
    return hy41_gate_qdq(x,g,blk,w)

@gate.register_fake
def _(x,g):
    return torch.empty_like(x)

def can_rotate(m,pos,q,k):
    return (pos.ndim==2 and pos.shape==(3,q.shape[0])
            and pos.dtype in (torch.int32,torch.int64)
            and q.is_cuda and q.ndim==3 and q.shape[1] in (16,32,64)
            and q.shape[2]==256 and q.is_contiguous()
            and k.ndim==2 and k.shape==(q.shape[0],64) and k.stride(-1)==1
            and q.dtype==k.dtype==torch.bfloat16 and q.device==k.device==pos.device
            and m.head_size==m.rotary_dim==64 and m.mrope_interleaved
            and tuple(m.mrope_section or ())==(12,10,10)
            and not m.is_neox_style and not m.apply_rotary_emb.enable_fp32_compute
            and m.cos_sin_cache.ndim==2 and m.cos_sin_cache.shape[1]==64
            and m.cos_sin_cache.is_contiguous() and not torch.is_grad_enabled())

def can_gate(layer,x,g):
    return (x.is_cuda and x.ndim==2 and x.shape==g.shape and x.shape[1] in (4096,8192,16384)
            and x.dtype==g.dtype==layer.weight.dtype==torch.bfloat16
            and x.device==g.device==layer.weight.device
            and x.is_contiguous() and g.is_contiguous() and layer.bias is None
            and layer.weight.ndim==2 and layer.weight.shape[1]==x.shape[1]
            and not torch.is_grad_enabled())

from .hy41_qnorm import hy41_qnorm

@torch.library.custom_op("hy41_d4::qnorm", mutates_args=(),device_types="cuda")
def qnorm(x:torch.Tensor,w:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor]:
    _observe("qnorm")
    return hy41_qnorm(x,w,eps)

@qnorm.register_fake
def _(x,w,eps):
    return (torch.empty_like(x,memory_format=torch.contiguous_format),
            torch.empty_like(x,memory_format=torch.contiguous_format))

def can_qnorm(norm,proj,x):
    return (x.is_cuda and x.ndim==2 and x.shape[-1]==1024 and x.stride(-1)==1
            and norm.pass_weight and norm.variance_size_override is None
            and norm.weight.shape==(1024,) and norm.weight.is_contiguous()
            and proj.bias is None and proj.tp_size==1 and proj.return_bias
            and proj.weight.ndim==2 and proj.weight.shape[1]==1024
            and x.dtype==norm.weight.dtype==proj.weight.dtype==torch.bfloat16
            and norm.weight.device==x.device==proj.weight.device
            and not torch.is_grad_enabled())
