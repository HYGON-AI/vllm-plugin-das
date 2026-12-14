"""Split a mixed batch at its host-known decode prefix and pack only live extend KV."""
import flash_attn_2_cuda as native
import torch
import triton
from triton.language import constexpr

from ..aot import binary_kernel


@binary_kernel("4a6bb4d26ea42bd5a53705edd351d13aea3a6f18a0b8497552cc3a54c85d31f0")
def _pack(K, V, LENGTH, TAB, CU, KBUF, VBUF, CK, CQ,
          LEAD, B, KP: constexpr, VP: constexpr, KH: constexpr, VH: constexpr,
          KT: constexpr, VT: constexpr, TS: constexpr,
          ROWS: constexpr, SCAN: constexpr):
    ...


def compact(p, lead, rows, capacity=None, max_k_prefix=None, fixed=False):
    q,k,v = (p[n] for n in ("q","k","v"))
    n = p["cu_seqlens_q"].numel()-1-lead
    out = p["out"]
    max_k = p["max_seqlen_k"]
    scale = p["softmax_scale"]
    if max_k_prefix is not None:
        max_k = max_k_prefix
    cap = triton.cdiv(capacity if capacity is not None else n*max_k,64)*64
    buf = torch.empty((2,cap,2,256),device=q.device,dtype=torch.bfloat16)
    kbuf,vbuf = buf.unbind(0)
    ck,cq = torch.empty((2,n+1),device=q.device,dtype=torch.int32).unbind(0)
    _pack[(triton.cdiv(max_k,rows),2,n)](
        k.view(torch.uint8),v.view(torch.uint8),p["seqused_k"],p["block_table"],
        p["cu_seqlens_q"],kbuf,vbuf,ck,cq,lead,n,k.stride(0),v.stride(0),
        k.stride(1),v.stride(1),k.stride(2),v.stride(2),p["block_table"].stride(0),
        rows,triton.next_power_of_2(n),num_warps=4)
    if lead:
        native.paged_attention(out[:lead].unsqueeze(1),q[:lead].unsqueeze(1),k,v,
                               scale,p["block_table"][:lead],p["seqused_k"][:lead],
                               None,"",p.get("q_descale"),p.get("k_descale"),
                               p.get("v_descale"),p["max_seqlen_k"],None,1,-1,-1,True)
    if fixed:
        if n != 1 or capacity != max_k:
            raise ValueError("Fixed dense launch requires one exact KV length")
        native.fwd(q[lead:].unsqueeze(0),kbuf[:max_k].unsqueeze(0),vbuf[:max_k].unsqueeze(0),
                   out[lead:].unsqueeze(0),None,0.,scale,True,-1,-1,0.,False,None,False,None,0.)
        return out
    native.varlen_fwd(q[lead:],kbuf,vbuf,out[lead:],cq,ck,None,None,None,None,
                      p["max_seqlen_q"],max_k,0.,scale,False,True,-1,-1,0.,False,
                      p.get("q_descale"),p.get("k_descale"),p.get("v_descale"),None,None)
    return out
