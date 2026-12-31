# SPDX-License-Identifier: Apache-2.0
"""Gather active E5M2 pages for the installed batch-invariant dense FA kernel."""

import torch
from vllm.triton_utils import tl, triton

from hcu_vllm_das.environment import optional_custom_ops_allowed


@triton.jit
def _gather_pair(
    K, V, KO, VO, Table, Cumulative,
    page_stride, token_stride, head_stride, row_stride, capacity, pages,
    PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    BLOCK: tl.constexpr, ROWS: tl.constexpr, PAD: tl.constexpr,
):
    seq = tl.program_id(1)
    begin = tl.load(Cumulative + seq)
    length = tl.load(Cumulative + seq + 1) - begin
    start = tl.program_id(0) * ROWS
    # Rows inside the batch are contiguous. Only the last sequence can
    # clear the masked tile at the end without overwriting another request.
    padded = tl.where(seq == tl.num_programs(1) - 1,
                      tl.minimum(length + PAD, capacity - begin), length)
    if start >= padded:
        return
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    row = start + tl.arange(0, ROWS)
    live = (row < length) & (row // PAGE < row_stride)
    pg = tl.load(Table + seq * row_stride + row // PAGE, mask=live, other=0)
    live = live & (pg >= 0) & (pg < pages)
    outer = pg.to(tl.int64) * page_stride + row % PAGE * token_stride
    inner = (col // DIM) * head_stride + col % DIM
    valid = col < HEADS * DIM
    read = live[:, None] & valid[None, :]
    source = outer[:, None] + inner[None, :]
    dest = (begin + row).to(tl.int64)[:, None] * (HEADS * DIM) + col[None, :]
    k = tl.load(K + source, mask=read, other=0)
    v = tl.load(V + source, mask=read, other=0)
    bounded = (row < padded) & (begin >= 0) & (row < capacity - begin)
    write = bounded[:, None] & valid[None, :]
    tl.store(KO + dest, k.to(tl.float8e5, bitcast=True).to(tl.float32), mask=write)
    tl.store(VO + dest, v.to(tl.float8e5, bitcast=True).to(tl.float32), mask=write)


def select_gather(kwargs):
    """Keep the original byte gather for unsupported views and master rollback."""
    if not optional_custom_ops_allowed():
        return None
    k, v = kwargs["k"], kwargs["v"]
    table, q = kwargs["block_table"], kwargs["q"]
    page_axis = 2 if kwargs["layout"] == "bhsd" else 1
    if (not k.is_cuda
            or k.ndim != 4 or k.dtype != torch.float8_e5m2 or v.dtype != k.dtype
            or k.shape != v.shape or k.stride() != v.stride() or k.stride(-1) != 1
            or q.dtype not in (torch.bfloat16, torch.float16)):
        return None
    cu, lengths = kwargs["cu_seqlens_q"], kwargs["seqused_k"]
    if (cu.ndim != 1 or cu.numel() < 2 or lengths.shape != (cu.numel() - 1,)
            or table.ndim != 2 or table.shape[0] < lengths.numel()
            or any(t.dtype != torch.int32 for t in (table, cu, lengths))
            or any(t.device != k.device for t in (q, v, table, cu, lengths))):
        raise ValueError("Invalid E5M2 batch offsets, lengths or page table")
    if not 0 < kwargs["max_seqlen_k"] <= table.shape[1] * k.shape[page_axis]:
        return None
    return _gather


def _gather(key, value, table, cumulative, capacity, dtype):
    from .e4m3_attention import _VARLEN_KV_TILE

    _, page, heads, dim = key.shape
    batch = cumulative.numel() - 1
    out_k = torch.empty((capacity, heads, dim), dtype=dtype, device=key.device)
    out_v = torch.empty_like(out_k)
    # Use a static grid under capture. The kernel reads updated lengths
    # and the new physical page IDs at every replay, without a CPU sync.
    rows, block = 4, 1024
    grid = (triton.cdiv(triton.cdiv(capacity, batch) + _VARLEN_KV_TILE, rows),
            batch, triton.cdiv(heads * dim, block))
    _gather_pair[grid](
        key.view(torch.uint8), value.view(torch.uint8), out_k, out_v, table, cumulative,
        *key.stride()[:3], table.stride(0), capacity, key.shape[0],
        page, heads, dim, block, rows, _VARLEN_KV_TILE,
    )
    return out_k, out_v
