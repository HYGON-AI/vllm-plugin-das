# SPDX-License-Identifier: Apache-2.0
"""Expand a request's visible E4M3 pages once for the current PCP score call.

On gfx936 the FP8 version of tl.dot in the G4 scorer lowers to FP16
matrix instructions with software FP8 conversion for both operands.
The cache is unchanged. No workspace persists across layers or forwards.
"""

import torch
from vllm.triton_utils import tl, triton

from .pcp_grouped_mqa import _score


@triton.jit
def _request_limits(Owner, Upper, Limit, Rows):
    req = tl.program_id(0)
    row = tl.arange(0, 1024)
    owner = tl.load(Owner + row, row < Rows, -1)
    upper = tl.load(Upper + row, row < Rows, 0)
    tl.store(Limit + req, tl.max(tl.where(owner == req, upper, 0), 0))


# Columns changes with the visible context. It only determines scalar page
# coordinates, not vector memory alignment. Reuse the kernel across widths.
@triton.jit(do_not_specialize=["Columns"])
def _visible_pages(KV, Scale, Table, Limit, K16, SC, Valid, Pitch, TableRow,
                   Pages, Columns):
    slot = tl.program_id(0)
    chunk = tl.program_id(1)
    req = slot // Columns
    col = slot - req * Columns
    length = tl.load(Limit + req) - col * 64
    if length > 0:
        page = tl.load(Table + req * TableRow + col)
        valid = (page >= 0) & (page < Pages)
        if (not valid) & (chunk == 0):
            tl.atomic_xchg(Valid, 0)
        base = tl.where(valid, page, 0).to(tl.int64) * Pitch
        offsets = chunk * 1024 + tl.arange(0, 1024)
        data = tl.load(KV + base + offsets, valid & (offsets < length * 128), 0.)
        tl.store(K16 + slot * 8192 + offsets, data.to(tl.float16))
        if chunk == 0:
            idx = tl.arange(0, 64)
            val = tl.load(Scale + base // 4 + 2048 + idx, valid & (idx < length), 0.)
            tl.store(SC + slot * 64 + idx, val)


@triton.jit
def _expand_q(Q, Q16):
    idx = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Q16 + idx, tl.load(Q + idx).to(tl.float16))


def expanded_logits(q, cache, weights, upper, owner, request_table, width):
    """The caller checked G4 admission and the workspace budget."""
    n = q.shape[0]
    batch, columns = request_table.shape[0], width // 64
    assert n % 4 == 0 and 0 < n <= 1024
    assert q.is_contiguous() and q.dtype == torch.float8_e4m3fn and q.shape == (n, 1, 16, 128)
    assert owner.shape == upper.shape == (n,) and owner.dtype == torch.int64
    assert upper.dtype == torch.int32 and weights.dtype == torch.float32 and weights.shape == (n, 16)
    assert request_table.ndim == 2 and request_table.shape[1] >= columns
    assert request_table.stride(1) == 1 and request_table.dtype == torch.int32
    assert width % 64 == 0 and 0 < batch * columns <= 4096
    assert all(t.device == q.device for t in (cache, weights, upper, owner, request_table))
    device = q.device
    count = batch * columns
    limits = torch.empty((batch,), dtype=torch.int32, device=device)
    keys = torch.empty((count, 8192), dtype=torch.float16, device=device)
    scales = torch.empty((count, 64), dtype=torch.float32, device=device)
    valid = torch.ones(1, device=device, dtype=torch.int32)
    q16 = torch.empty_like(q, dtype=torch.float16)
    upper, owner = upper.contiguous(), owner.contiguous()
    flat = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    _request_limits[(batch,)](owner, upper, limits, n)
    _visible_pages[(count, 8)](
        flat.view(q.dtype), flat.view(torch.float32), request_table, limits, keys, scales,
        valid, flat.stride(0), request_table.stride(0), cache.shape[0], columns,
        num_warps=4, num_stages=1,
    )
    _expand_q[(n * 2,)](q, q16, num_warps=4)
    table = torch.arange(count, dtype=torch.int32, device=device).view(batch, columns)[owner]
    logits = torch.empty((n, width), dtype=torch.float32, device=device)
    _score[(n // 4, columns)](
        q16, keys, scales, weights.contiguous(), upper, owner, table, logits, valid,
        keys.stride(0), width, table.stride(0), count,
        num_warps=1, num_stages=1,
    )
    torch._assert_async(valid, "Invalid live IndexPool page ID")
    return logits
