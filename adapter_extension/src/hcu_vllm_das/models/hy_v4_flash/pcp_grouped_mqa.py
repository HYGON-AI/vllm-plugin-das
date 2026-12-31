# SPDX-License-Identifier: Apache-2.0
"""Automatic non-MX H16 IndexPool scoring for local HY4 Flash queries."""
import os

import torch
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.triton_utils import tl, triton

FLAG = "HCU_HY4_FLASH_PCP_MQA_G4"


def enabled(heads):
    """Check the scoring format, independently of worker placement."""
    mode = os.environ.get(FLAG, "1")
    if mode == "0":
        return False
    if mode != "1":
        raise ValueError(f"{FLAG} expects 0 or 1")
    from ...environment import fp8_fusions_enabled

    # Follow the default-on FP8 policy while respecting an explicit rollback.
    # Only the local H16 layout is required by the dot product. Group selection
    # and compression happen outside this kernel. IndexPool owns a separate
    # byte cache. The main attention cache dtype does not determine its layout.
    if (not fp8_fusions_enabled() or envs.VLLM_BATCH_INVARIANT or heads != 16
            or not torch.cuda.is_available()):
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.gcnArchName.split(":")[0] == "gfx936"


def query_chunk(width, budget):
    # Bound the row offsets of the score tensor and respect the logits budget.
    # Each workgroup consumes four complete rows. Larger local batches split
    # into multiple calls instead of depending on tokens per worker.
    # _request_limits reduces up to 1024 rows per launch.
    rows = min(1024, min(budget, 2**31 - 1) // width)
    return rows - rows % 4


def admit_expansion(tokens, request_table, width):
    # At most 64 MiB of keys, 1 MiB of scales, 4 MiB of Q and 4 MiB
    # of row indices. The score tensor was already present in the G4 path.
    return (0 < tokens <= 1024 and tokens % 4 == 0
            and width > 0 and width % 64 == 0
            and request_table.ndim == 2 and request_table.shape[1] >= width // 64
            and request_table.stride(1) == 1
            and 0 < request_table.shape[0] * (width // 64) <= 4096)


def full_graph(mode):
    # V2 invokes forward(NONE) inside torch.cuda.graph. PIECEWISE does
    # not guarantee that the indexer gets a capture-safe scoring width.
    return (mode == CUDAGraphMode.FULL
            or (mode == CUDAGraphMode.NONE and torch.cuda.is_current_stream_capturing()))


def admit(mode, km, q, cache, width, budget):
    """Shape-only decisions. No device lengths or page IDs come back to Python."""
    n = km.num_actual_tokens
    table = km.block_table
    return (
        mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL)
        and n > 0 and n % 4 == 0
        and width > 0 and width % 64 == 0 and query_chunk(width, budget) >= 4
        and cache.device.type == "cuda" and cache.dtype == torch.uint8
        and cache.ndim == 3 and cache.shape[0] > 0 and cache.shape[1:] == (64, 132)
        # A page is 8192 E4M3 bytes followed by 64 float scales.
        # The containing allocation can have any aligned, nonoverlapping pitch.
        and cache.stride()[1:] == (132, 1) and cache.stride(0) >= 8448
        and cache.stride(0) % 16 == 0
        and cache.storage_offset() % 16 == 0
        and table.device == cache.device and table.dtype == torch.int32
        and table.ndim == 2 and table.shape[1] >= width // 64
        # Avoid running grouped prefill for a decode batch with fewer
        # than one group of queries per request on average.
        and 0 < table.shape[0] <= n // 4
        and q.device == cache.device and q.dtype == torch.float8_e4m3fn
        and q.shape == (n * 16, 128) and q.is_contiguous()
        and (mode != CUDAGraphMode.PIECEWISE or not torch.cuda.is_current_stream_capturing())
    )


# The request table stride and number of pages vary with the batch. They
# affect scalar table indexing and bounds checks, not the dot product layout.
@triton.jit(do_not_specialize=["BT_STRIDE", "PAGES"])
def _score(Q, KV, SC, W, LENS, OWNERS, TABLE, OUT, VALID,
           PITCH, WIDTH, BT_STRIDE, PAGES, GROUP: tl.constexpr):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    rows = group * GROUP + tl.arange(0, GROUP)
    lens = tl.load(LENS + rows)
    own = tl.load(OWNERS + rows)
    live = tile * 64 < lens
    # TABLE has already been indexed by each query's local owner. Ignore
    # uninitialized page numbers in the padded region of every request.
    pages = tl.load(TABLE + rows * BT_STRIDE + tile, mask=live, other=-1)
    bad = live & ((pages < 0) | (pages >= PAGES))
    if tl.max(bad.to(tl.int32), 0) != 0:
        tl.atomic_xchg(VALID, 0)
    pages = tl.where(bad, -1, pages)
    page = tl.max(pages, 0)
    # Padded rows have no page. They may share the live rows' dot product
    # because their output is zeroed, even when replay changes the lengths.
    same = (tl.min(tl.where(live, pages, page), 0) == page) & (
        tl.min(own, 0) == tl.max(own, 0)
    )
    col = tl.arange(0, 64)
    pos = tile * 64 + col
    d = tl.arange(0, 128)
    if page < 0:
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None], 0.)
    elif same:
        h = tl.arange(0, GROUP * 16)
        q = tl.load(Q + (group * (GROUP * 16) + h[:, None]) * 128 + d[None, :])
        base = page.to(tl.int64) * PITCH
        mask = pos < tl.max(lens, 0)
        kv = tl.load(KV + base + col[:, None] * 128 + d[None, :],
                     mask=mask[:, None], other=0.)
        if KV.dtype.element_ty == tl.float16:
            scale = tl.load(SC + base // 128 + col, mask=mask, other=0.)
        else:
            scale = tl.load(SC + base // 4 + 2048 + col, mask=mask, other=0.)
        w = tl.load(W + group * (GROUP * 16) + h)
        s = tl.maximum(tl.dot(kv.to(q.dtype), tl.trans(q)), 0.) * w[None, :]
        logits = tl.sum(tl.reshape(s, (64, GROUP, 16)), axis=2) * scale[:, None]
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None],
                 tl.where(pos[:, None] < lens[None, :], logits, 0.))
    else:
        # Request boundary, different physical pages or partly padded tile.
        # Score each row independently; never reuse another request's K.
        for offset in range(GROUP):
            row = group * GROUP + offset
            length = tl.load(LENS + row)
            idx = tl.load(TABLE + row * BT_STRIDE + tile,
                          mask=tile * 64 < length, other=-1)
            valid = (idx >= 0) & (idx < PAGES)
            base = tl.where(valid, idx, 0).to(tl.int64) * PITCH
            mask = valid & (pos < length)
            head = tl.arange(0, 16)
            q = tl.load(Q + (row * 16 + head[:, None]) * 128 + d[None, :])
            kv = tl.load(KV + base + col[:, None] * 128 + d[None, :],
                         mask=mask[:, None], other=0.)
            if KV.dtype.element_ty == tl.float16:
                scale = tl.load(SC + base // 128 + col, mask=mask, other=0.)
            else:
                scale = tl.load(SC + base // 4 + 2048 + col, mask=mask, other=0.)
            w = tl.load(W + row * 16 + head)
            x = tl.maximum(tl.dot(kv.to(q.dtype), tl.trans(q)), 0.) * w[None, :]
            tl.store(OUT + row * WIDTH + pos, tl.where(mask, tl.sum(x, 1) * scale, 0.))


def graph_group(rows, requests):
    """Use wider tiles for aligned runs, without assuming uniformity on replay."""
    return 8 if rows % (8 * requests) == 0 else 4


def grouped_logits(q, cache, weights, upper, owner, table, width, *, graph_tile=None):
    """Called only after admit(). upper is zero for PCP padding, not clamped to 1."""
    n = q.shape[0]
    assert q.shape == (n, 1, 16, 128) and n % 4 == 0 and q.is_contiguous()
    assert weights.shape == (n, 16) and weights.dtype == torch.float32
    assert upper.shape == owner.shape == (n,) and upper.dtype == torch.int32
    assert owner.dtype == torch.int64 and table.shape[0] == n and table.stride(1) == 1
    assert all(t.device == cache.device for t in (q, weights, upper, owner, table))
    flat = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    logits = torch.empty((n, width), device=q.device, dtype=torch.float32)
    valid = torch.ones(1, device=q.device, dtype=torch.int32)
    # gfx936 expands E4M3 to FP16 for the dot. In a captured scoring call,
    # convert Q once instead of once per page; keep the original cache bytes.
    group = graph_tile or 4
    assert group in (4, 8) and n % group == 0
    query = q.to(torch.float16) if graph_tile else q
    _score[(n // group, width // 64)](
        query, flat.view(q.dtype), flat.view(torch.float32), weights.contiguous(),
        upper.contiguous(), owner.contiguous(), table, logits, valid,
        flat.stride(0), width, table.stride(0), cache.shape[0], group,
        num_warps=group // 4, num_stages=1,
    )
    torch._assert_async(valid, "Invalid live IndexPool page ID")
    return logits
