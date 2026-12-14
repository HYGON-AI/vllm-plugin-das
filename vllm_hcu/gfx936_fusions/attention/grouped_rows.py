"""Tile the extend suffix into exact fixed-query causal PA calls."""
import flash_attn_2_cuda as native
import torch
import triton
from triton.language import constexpr

from ..aot import binary_kernel


@binary_kernel("3e4c50b1a16dfc845a0d3a652df40096cc4df01be31261e67b988d62bbbe5834")
def _group_meta(CU,KL,TAB,PAGES,LENS,MAP,LEAD,B: constexpr,
                P: constexpr,WIDTH: constexpr,TS: constexpr,
                SCAN: constexpr,NC: constexpr):
    ...


@binary_kernel("e0342a6a5140f15a26cda6cde1d1479a73f289651e092743ff7f1d86c008724a")
def _copy_rows(X,Y,MAP,UNPACK: constexpr):
    ...


def grouped(p, lead, lengths, width):
    q,k,v=(p[n] for n in ("q","k","v"))
    out=p["out"]
    scale=p["softmax_scale"]
    max_k=p["max_seqlen_k"]
    table=p["block_table"]
    scales=(p.get("q_descale"),p.get("k_descale"),p.get("v_descale"))
    extras=lengths[lead:]
    num_groups=sum(triton.cdiv(n,width) for n in extras)
    padded = num_groups * width != q.size(0) - lead
    columns=triton.cdiv(max_k,64)
    pages=torch.empty((num_groups,columns),dtype=torch.int32,device=q.device)
    ends=torch.empty(num_groups,dtype=torch.int32,device=q.device)
    mapping=torch.empty(q.size(0)-lead,dtype=torch.int32,device=q.device)
    _group_meta[(triton.cdiv(max(extras),width),len(extras),triton.cdiv(columns,128))](
        p["cu_seqlens_q"],p["seqused_k"],table,pages,ends,mapping,lead,len(extras),
        width,columns,table.stride(0),triton.next_power_of_2(len(extras)),128,num_warps=4)
    if not padded:
        pq=q[lead:].view(-1,width,16,256)
        po=out[lead:].view_as(pq)
    else:
        # Invalid left-padding lanes are independent query rows; initialize
        # them so even fully masked padding is finite for the vendor path.
        pq=torch.zeros((num_groups,width,16,256),dtype=q.dtype,device=q.device)
        po=torch.empty_like(pq)
        grid = (mapping.numel(), 16)
        unpack_args = po, out[lead:], mapping, True
        # Resolve the final binary before the native attention writes out.
        _copy_rows.run(*unpack_args, grid=grid, warmup=True, num_warps=4)
        _copy_rows[grid](q[lead:], pq, mapping, False, num_warps=4)
    if lead:
        native.paged_attention(out[:lead].unsqueeze(1),q[:lead].unsqueeze(1),k,v,scale,
                               table[:lead],p["seqused_k"][:lead],None,"",*scales,max_k,
                               None,1,-1,-1,True)
    native.paged_attention(po,pq,k,v,scale,pages,ends,None,"",*scales,max_k,None,1,-1,-1,True)
    if padded:
        _copy_rows[grid](*unpack_args, num_warps=4)
    return out
