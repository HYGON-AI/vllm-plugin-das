"""In-place MRoPE for HY4-Flash attention (last 64 dims of q heads + k_pe).

Used on the CUDA/HIP side inside the attention custom-op leaf so Inductor no
longer emits a full-q clone+copy kernel for the slice assignment.
Semantics match MRotaryEmbedding.forward_native with mrope_section [12,10,10]
and mrope_interleaved=True, is_neox_style=False (GPT-J adjacent pairs).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_q_last64_kernel(
    q_ptr, pos_ptr, cache_ptr, T,
    pos_st0, pos_st1,
    q_st_t: tl.constexpr, q_st_h: tl.constexpr,
    NPAIR: tl.constexpr, BLOCK: tl.constexpr,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    p = blk * BLOCK + tl.arange(0, BLOCK)
    mask = p < NPAIR
    head = p // 32
    pair = p % 32
    ptok = tok.to(tl.int64) * pos_st1
    row0 = tl.load(pos_ptr + ptok)
    row1 = tl.load(pos_ptr + pos_st0 + ptok)
    row2 = tl.load(pos_ptr + 2 * pos_st0 + ptok)
    sec = pair % 3
    use = pair < 30
    row = tl.where(use, tl.where(sec == 1, row1, tl.where(sec == 2, row2, row0)), row0)
    row = row.to(tl.int64)
    c = tl.load(cache_ptr + row * 64 + pair, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(cache_ptr + row * 64 + 32 + pair, mask=mask, other=0.0).to(tl.float32)
    addr = tok.to(tl.int64) * q_st_t + head.to(tl.int64) * q_st_h + 96 + pair
    u = tl.load(q_ptr + addr, mask=mask, other=0).to(tl.uint32, bitcast=True)
    lo = (u & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    hi = (u >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    o0 = (lo * c - hi * s).to(tl.bfloat16)
    o1 = (hi * c + lo * s).to(tl.bfloat16)
    b0 = o0.to(tl.uint16, bitcast=True).to(tl.uint32)
    b1 = o1.to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(q_ptr + addr, (b0 | (b1 << 16)).to(tl.int32, bitcast=True), mask=mask)


@triton.jit
def _rope_kpe_last64_kernel(
    k_ptr, pos_ptr, cache_ptr, total,
    k_st_t, pos_st0, pos_st1,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    tok = idx // 32
    pair = idx % 32
    ptok = tok.to(tl.int64) * pos_st1
    row0 = tl.load(pos_ptr + ptok)
    row1 = tl.load(pos_ptr + pos_st0 + ptok)
    row2 = tl.load(pos_ptr + 2 * pos_st0 + ptok)
    sec = pair % 3
    use = pair < 30
    row = tl.where(use, tl.where(sec == 1, row1, tl.where(sec == 2, row2, row0)), row0)
    row = row.to(tl.int64)
    c = tl.load(cache_ptr + row * 64 + pair, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(cache_ptr + row * 64 + 32 + pair, mask=mask, other=0.0).to(tl.float32)
    addr = tok.to(tl.int64) * k_st_t + pair * 2
    k0 = tl.load(k_ptr + addr, mask=mask, other=0.0).to(tl.float32)
    k1 = tl.load(k_ptr + addr + 1, mask=mask, other=0.0).to(tl.float32)
    o0 = (k0 * c - k1 * s).to(tl.bfloat16)
    o1 = (k1 * c + k0 * s).to(tl.bfloat16)
    tl.store(k_ptr + addr, o0, mask=mask)
    tl.store(k_ptr + addr + 1, o1, mask=mask)


def rope_inplace_supported(owner):
    rot = getattr(owner, "rotary_emb", None)
    return (
        rot is not None
        and getattr(rot, "head_size", None) == 64
        and getattr(rot, "rotary_dim", None) == 64
        and getattr(rot, "is_neox_style", False) is False
        and list(getattr(rot, "mrope_section", None) or []) == [12, 10, 10]
        and bool(getattr(rot, "mrope_interleaved", False))
    )


def rope_inplace(owner, positions, q, k_pe):
    """Apply mrope in place to q[...,192:256] and k_pe[...,0:64]."""
    rot = owner.rotary_emb
    T = q.shape[0]
    H = q.shape[1]
    cache = rot.cos_sin_cache
    if (
        q.dtype != torch.bfloat16
        or k_pe.dtype != torch.bfloat16
        or not q.is_contiguous()
        or q.shape[2] != 256
        or k_pe.shape[-1] != 64
        or k_pe.numel() != T * 64
        or positions.shape[-1] != T
        or positions.stride(-1) != 1
        or cache.dtype != torch.bfloat16
        or cache.shape[1] < 64
        or not cache.is_contiguous()
    ):
        raise RuntimeError("rope_inplace unsupported layout")

    q_i32 = q.view(torch.int32)  # [T,H,128], last 32 int32 = last 64 bf16
    npair = H * 32
    if npair <= 1024:
        block = max(32, triton.next_power_of_2(npair))
        warps = 1
    else:
        block = 2048
        warps = 2
    grid = (T, triton.cdiv(npair, block))
    pos_st0 = positions.stride(0)
    pos_st1 = positions.stride(1)
    _rope_q_last64_kernel[grid](
        q_i32, positions, cache, T,
        pos_st0, pos_st1,
        H * 128, 128, npair, block,
        num_warps=warps,
    )
    total = T * 32
    k_st_t = k_pe.stride(0)
    kpe_block = 256
    _rope_kpe_last64_kernel[(triton.cdiv(total, kpe_block),)](
        k_pe, positions, cache, total,
        k_st_t, pos_st0, pos_st1,
        BLOCK=kpe_block, num_warps=4,
    )
    return q, k_pe
