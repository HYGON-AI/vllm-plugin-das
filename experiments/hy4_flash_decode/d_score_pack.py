# SPDX-License-Identifier: Apache-2.0
"""Prepare the H16 IndexPool query, weights, block table and lengths in one launch."""

import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    X,
    W,
    S,
    TABLE,
    OWNER,
    UPPER,
    Q,
    WEIGHTS,
    PAGES,
    LENGTHS,
    FACTOR: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    i = tl.arange(0, 256)
    # 16 blocks per row. Each copies 256 query bytes or writes padding.
    j = part * 256 + i
    raw = tl.load(X + row * 2048 + j, j < 2048, 0)
    tl.store(Q + row * 4096 + j, raw)
    if part == 0:
        h = tl.arange(0, 32)
        w = tl.load(W + row * 16 + h, h < 16, 0).to(tl.float32)
        scale = tl.load(S + row * 16 + h, h < 16, 0)
        tl.store(WEIGHTS + row * 32 + h, (w * FACTOR) * scale)
        tl.store(LENGTHS + row, tl.maximum(tl.load(UPPER + row), 1))
    if part * 256 < WIDTH:
        owner = tl.load(OWNER + row)
        val = tl.load(TABLE + owner * STRIDE + j, j < WIDTH, 0)
        tl.store(PAGES + row * WIDTH + j, val, j < WIDTH)


def supported(x, w, scale, table, owner, upper):
    n = upper.numel()
    return (
        1 <= n <= 128
        and upper.shape == (n,)
        and upper.dtype == torch.int32
        and x.shape == (16 * n, 128)
        and x.dtype == torch.float8_e4m3fn
        and w.shape == (n, 16)
        and w.dtype in (torch.bfloat16, torch.float32)
        and scale.shape == (16 * n,)
        and scale.dtype == torch.float32
        and table.ndim == 2
        and table.dtype == torch.int32
        and 1 <= table.shape[1] <= 4096
        and table.shape[0] > 0
        and table.stride(1) == 1
        and table.stride(0) >= table.shape[1]
        and table.device == x.device
        and owner.shape == (n,)
        and owner.dtype == torch.int64
        and all(
            t.is_contiguous() and t.device == x.device
            for t in (x, w, scale, owner, upper)
        )
    )


def launch(x, w, scale, table, owner, upper):
    n = upper.numel()
    q = torch.empty((n, 32, 128), device=x.device, dtype=torch.uint8)
    weights = torch.empty((n, 32), device=x.device, dtype=torch.float32)
    pages = torch.empty((n, table.shape[1]), device=x.device, dtype=table.dtype)
    lengths = torch.empty((n, 1), device=x.device, dtype=torch.int32)
    _pack[(n, 16)](
        x.view(torch.uint8),
        w,
        scale,
        table,
        owner,
        upper,
        q,
        weights,
        pages,
        lengths,
        16**-0.5 * 128**-0.5,
        table.stride(0),
        table.shape[1],
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q.view(torch.float8_e4m3fn), weights, pages, lengths


_seen = set()


def try_pack(x, w, scale, table, owner, upper):
    # Owner is clamped in _query_metadata, also on padded graph rows.
    if not x.is_cuda or not supported(x, w, scale, table, owner, upper):
        return None
    result = launch(x, w, scale, table, owner, upper)
    key = (upper.numel(), torch.cuda.is_current_stream_capturing())
    if key not in _seen:
        _seen.add(key)
        logging.getLogger("vllm").info(
            "HY4 IndexPool score pack rows=%d width=%d capture=%s",
            key[0],
            table.shape[1],
            key[1],
        )
    return result
