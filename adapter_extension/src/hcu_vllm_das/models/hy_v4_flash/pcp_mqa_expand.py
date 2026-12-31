# SPDX-License-Identifier: Apache-2.0
"""Expand a request's visible E4M3 pages once for the current PCP score call.

On gfx936 the FP8 version of tl.dot in the G4 scorer lowers to FP16
matrix instructions with software FP8 conversion for both operands.
The cache is unchanged. No workspace persists across layers or forwards.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _request_limits(Owner, Upper, Limit, Rows, Valid, Safe):
    req = tl.program_id(0)
    row = tl.arange(0, 1024)
    owner = tl.load(Owner + row, row < Rows, -1)
    upper = tl.load(Upper + row, row < Rows, 0)
    if req == 0:
        # Validate once before narrowing the owner IDs. The scorer consumes
        # one ID per query in place of an expanded per-query page table.
        bad = (row < Rows) & ((owner < 0) | (owner >= tl.num_programs(0)))
        tl.store(Safe + row, tl.where(bad, 0, owner).to(tl.int32), row < Rows)
        if tl.max(bad.to(tl.int32), 0) != 0:
            tl.atomic_xchg(Valid, 0)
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


@triton.jit
def _score_expanded(Q, KV, SC, W, LENS, OWNERS, OUT, WIDTH, GROUP: tl.constexpr):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    rows = group * GROUP + tl.arange(0, GROUP)
    pos = tile * 64 + tl.arange(0, 64)
    lens = tl.load(LENS + rows)
    owners = tl.load(OWNERS + rows)
    owner = tl.max(owners, 0)
    stop = tl.max(lens, 0)
    if stop <= tile * 64:
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None], 0.)
    elif tl.min(owners, 0) == owner:
        # Each request has a dense run of pages in this temporary workspace.
        # The expansion budget bounds every K offset to 4096 * 64 * 128.
        heads = group * (GROUP * 16) + tl.arange(0, GROUP * 16)
        slot = owner * WIDTH + pos
        d = tl.arange(0, 128)
        q = tl.load(Q + heads[:, None] * 128 + d[None, :])
        kv = tl.load(KV + slot[:, None] * 128 + d[None, :],
                     mask=pos[:, None] < stop, other=0.)
        acc = tl.dot(kv, tl.trans(q))
        scale = tl.load(SC + slot, mask=pos < stop, other=0.)
        weights = tl.load(W + heads)
        scores = tl.maximum(acc, 0.) * weights[None, :]
        logits = tl.sum(tl.reshape(scores, (64, GROUP, 16)), axis=2) * scale[:, None]
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None],
                 tl.where(pos[:, None] < lens[None, :], logits, 0.))
    else:
        # A group can straddle request boundaries. Never share K across owners.
        for offset in range(GROUP):
            row = group * GROUP + offset
            upper = tl.load(LENS + row)
            who = tl.load(OWNERS + row)
            slot = who * WIDTH + pos
            heads = row * 16 + tl.arange(0, 16)
            d = tl.arange(0, 128)
            q = tl.load(Q + heads[:, None] * 128 + d[None, :])
            kv = tl.load(KV + slot[:, None] * 128 + d[None, :],
                         mask=pos[:, None] < upper, other=0.)
            scale = tl.load(SC + slot, mask=pos < upper, other=0.)
            weights = tl.load(W + heads)
            scores = tl.maximum(tl.dot(kv, tl.trans(q)), 0.) * weights[None, :]
            tl.store(OUT + row * WIDTH + pos,
                     tl.where(pos < upper, tl.sum(scores, 1) * scale, 0.))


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
    safe = torch.empty_like(upper)
    _request_limits[(batch,)](owner, upper, limits, n, valid, safe)
    _visible_pages[(count, 8)](
        flat.view(q.dtype), flat.view(torch.float32), request_table, limits, keys, scales,
        valid, flat.stride(0), request_table.stride(0), cache.shape[0], columns,
        num_warps=4, num_stages=1,
    )
    _expand_q[(n * 2,)](q, q16, num_warps=4)
    logits = torch.empty((n, width), dtype=torch.float32, device=device)
    # Admission guarantees a multiple of four rows. Never round up the input.
    group = 8 if n % 8 == 0 else 4
    _score_expanded[(n // group, columns)](
        q16, keys, scales, weights.contiguous(), upper, safe, logits,
        width, group, num_warps=4, num_stages=1,
    )
    torch._assert_async(valid, "Invalid IndexPool request or live page ID")
    return logits
