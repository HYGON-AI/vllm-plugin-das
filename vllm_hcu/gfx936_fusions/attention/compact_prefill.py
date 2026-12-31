"""Split a mixed batch at its host-known decode prefix and pack only live extend KV."""
import os

import flash_attn_2_cuda as native
import torch
import triton
from triton.language import constexpr

from ..aot import BinaryUnavailable, binary_kernel

_VARLEN_TILE = 256
_PAD_PROMPT = os.getenv("VLLM_HCU_QWEN_PROMPT_STRIDE544") == "1"
_PACK_ABI = "4a6bb4d26ea42bd5a53705edd351d13aea3a6f18a0b8497552cc3a54c85d31f0"


@binary_kernel(_PACK_ABI)
def _pack(K, V, LENGTH, TAB, CU, KBUF, VBUF, CK, CQ,
          LEAD, B, KP: constexpr, VP: constexpr, KH: constexpr, VH: constexpr,
          KT: constexpr, VT: constexpr, TS: constexpr,
          ROWS: constexpr, SCAN: constexpr):
    ...


def _pack_kv(p, kbuf, vbuf, ck, cq, lead, rows, max_k, wide=False, stride=512):
    k, v, table = p["k"], p["v"], p["block_table"]
    n = ck.numel() - 1
    grid = (triton.cdiv(max_k, rows), 2, n)
    args = (
        k.view(torch.uint8), v.view(torch.uint8), p["seqused_k"], table,
        p["cu_seqlens_q"], kbuf, vbuf, ck, cq, lead, n, k.stride(0), v.stride(0),
        k.stride(1), v.stride(1), k.stride(2), v.stride(2), table.stride(0),
        rows, triton.next_power_of_2(n),
    )
    # The packaged binary only supports contiguous rows.
    if not wide and stride == 512:
        try:
            _pack[grid](*args, num_warps=4)
            return
        except BinaryUnavailable:
            if lead or getattr(_pack, "hash", None) != _PACK_ABI:
                raise
    # Only the pure-prompt source kernel widens page IDs before multiplying.
    from vllm_hcu.platforms.envs import custom_ops_enabled

    if lead or not custom_ops_enabled():
        raise BinaryUnavailable("No compatible pure-prompt packer")
    from vllm_hcu.ops.qwen_prompt_pack import pack_prompt

    if stride != 512:
        args += (stride,)
    pack_prompt[grid](*args, num_warps=4)


def compact(p, lead, rows, capacity, max_k, fixed, pa_pages):
    q = p["q"]
    n = p["cu_seqlens_q"].numel()-1-lead
    out = p["out"]
    scale = p["softmax_scale"]
    if fixed and (n != 1 or capacity != max_k):
        raise ValueError("Fixed dense launch requires one exact KV length")
    cap = triton.cdiv(capacity, 64) * 64 + (0 if fixed else _VARLEN_TILE)
    stride = 512
    if (_PAD_PROMPT and not fixed and not lead and 1 <= n <= 4 and rows == 8
            and 1088 <= p["max_seqlen_q"] and q.shape[0] <= 24576
            and 8192 <= capacity <= 40960):
        stride = 544
    buf = torch.empty_strided((2, cap, 2, 256), (cap * stride, stride, 256, 1),
                              device=q.device, dtype=torch.bfloat16)
    kbuf,vbuf = buf.unbind(0)
    ck,cq = torch.empty((2,n+1),device=q.device,dtype=torch.int32).unbind(0)
    _pack_kv(p, kbuf, vbuf, ck, cq, lead, rows, max_k, pa_pages is None, stride)
    if lead:
        # _pack uses the original strides. Only native PA needs virtual pages.
        pa_key, pa_value, pa_table = pa_pages
        native.paged_attention(out[:lead].unsqueeze(1),q[:lead].unsqueeze(1),pa_key,pa_value,
                               scale,pa_table[:lead],p["seqused_k"][:lead],
                               None,"",p.get("q_descale"),p.get("k_descale"),
                               p.get("v_descale"),p["max_seqlen_k"],None,1,-1,-1,True)
    if fixed:
        native.fwd(q[lead:].unsqueeze(0),kbuf[:max_k].unsqueeze(0),vbuf[:max_k].unsqueeze(0),
                   out[lead:].unsqueeze(0),None,0.,scale,True,-1,-1,0.,False,None,False,None,0.)
        return out
    # Like prefill_workspace, protect masked reads in the last varlen tile.
    # Both packers write only live rows. Capacity is a scheduler upper bound.
    tail = torch.arange(_VARLEN_TILE, device=q.device) + ck[-1]
    buf.index_fill_(1, tail, 0)
    native.varlen_fwd(q[lead:],kbuf,vbuf,out[lead:],cq,ck,None,None,None,None,
                      p["max_seqlen_q"],max_k,0.,scale,False,True,-1,-1,0.,False,
                      p.get("q_descale"),p.get("k_descale"),p.get("v_descale"),None,None)
    return out
