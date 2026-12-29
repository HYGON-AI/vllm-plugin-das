# SPDX-License-Identifier: Apache-2.0
"""Compact sparse positions and read E5M2 QSA pages for the b8 drafter."""

import torch
import triton
import triton.language as tl


@triton.jit
def _select(raw, lengths, dst, width: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    result = dst + row * 2048
    if length <= 2048:
        cols = tl.arange(0, 2048)
        tl.store(result + cols, cols, mask=cols < length)
    else:
        base = raw + row * width
        col = tl.arange(0, 4096)
        pos = tl.load(base + col, mask=col < width, other=-1)
        sink = (
            (pos == tl.load(base))
            | (pos == tl.load(base + 1))
            | (pos == tl.load(base + 2))
        )
        take = (pos >= 0) & (pos < length - 512) & ((col < 3) | ~sink)
        rank = tl.cumsum(take.to(tl.int32), axis=0) - 1
        tl.store(result + rank, pos, mask=take & (rank < 1536))
        tail = tl.arange(0, 512)
        tl.store(result + 1536 + tail, length - 512 + tail)


@triton.jit
def _read(
    cache,
    table,
    ids,
    ks,
    vs,
    dst,
    valid,
    pages,
    cols,
    page_stride,
    head_stride,
    token_stride,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(ids + row)
    col = tl.maximum(pos, 0) // block
    page = tl.load(
        table + (row // 2048) * cols + col, mask=(pos >= 0) & (col < cols), other=-1
    )
    ok = (page >= 0) & (page < pages)
    tl.store(valid + row, ok)
    i = tl.arange(0, 1024)
    start = page.to(tl.int64) * page_stride + (pos % block) * token_stride
    byte = tl.load(cache + start + (i // 512) * head_stride + i % 512, mask=ok, other=0)
    # E5M2 is the high byte of IEEE FP16, including subnormals.
    fp = (byte.to(tl.uint16) << 8).to(tl.uint16).to(tl.float16, bitcast=True)
    scale = tl.where(i % 512 < 256, tl.load(ks), tl.load(vs))
    tl.store(dst + row * 1024 + i, fp.to(tl.float32) * scale)


def read(cache, table, raw, lengths, ks, vs):
    n = len(lengths)
    if not (
        (0 < n <= 8 or n == 16)
        and raw.shape == (n, 2051)
        and lengths.shape == (n,)
        and raw.dtype in (torch.int32, torch.int64)
        and lengths.dtype in (torch.int32, torch.int64)
        and table.ndim == 2
        and table.size(0) == n
        and table.dtype in (torch.int32, torch.int64)
        and cache.ndim == 4
        and cache.shape[1::2] == (2, 512)
        and cache.size(2) > 0
        and cache.stride(3) == 1
        and cache.dtype in (torch.uint8, torch.float8_e5m2)
        and all(
            isinstance(s, torch.Tensor) and s.numel() == 1 and s.dtype == torch.float32
            for s in (ks, vs)
        )
        and cache.is_cuda
        and all(x.device == cache.device for x in (raw, lengths, table, ks, vs))
    ):
        return None
    ids = torch.full((n, 2048), -1, dtype=torch.int32, device=cache.device)
    _select[(n,)](raw.contiguous(), lengths.contiguous(), ids, raw.size(1))
    dst = torch.empty((n, 2048, 2, 512), dtype=torch.bfloat16, device=cache.device)
    valid = torch.empty_like(ids, dtype=torch.bool)
    _read[(n * 2048,)](
        cache.view(torch.uint8),
        table.contiguous(),
        ids,
        ks,
        vs,
        dst,
        valid,
        cache.size(0),
        table.size(1),
        *cache.stride()[:3],
        cache.size(2),
        num_warps=4,
    )
    return dst, valid
