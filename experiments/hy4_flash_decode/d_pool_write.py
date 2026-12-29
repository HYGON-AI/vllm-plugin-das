# SPDX-License-Identifier: Apache-2.0
"""Fused short-row writes for HY4's packed 64-entry FP8 IndexPool pages."""

import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _write(
    CACHE,
    TABLE,
    OWNERS,
    GROUPS,
    LIVE,
    BYTES,
    SCALE_BYTES,
    PAGE_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    i = tl.program_id(0)
    if tl.load(LIVE + i):
        owner = tl.load(OWNERS + i).to(tl.int64)
        group = tl.load(GROUPS + i).to(tl.int64)
        col = tl.minimum(group >> 6, COLUMNS - 1)
        page = tl.load(TABLE + owner * TABLE_STRIDE + col).to(tl.int64)
        base = page * PAGE_STRIDE
        slot = group & 63
        q = tl.arange(0, 128)
        tl.store(CACHE + base + slot * 128 + q, tl.load(BYTES + i * 128 + q))
        s = tl.arange(0, 4)
        tl.store(CACHE + base + 8192 + slot * 4 + s, tl.load(SCALE_BYTES + i * 4 + s))


def supported(cache, table, owners, groups, active, quant, scales):
    n = groups.numel()
    return (
        0 < n <= 64
        and cache.ndim == 3
        and cache.shape[1:] == (64, 132)
        and cache.dtype == torch.uint8
        and cache.stride(0) >= 64 * 132
        and cache.stride()[1:] == (132, 1)
        and table.ndim == 2
        and min(table.shape) > 0
        and table.stride(1) == 1
        and table.dtype in (torch.int32, torch.int64)
        and owners.dtype == torch.int32
        and groups.dtype == torch.int64
        and active.dtype == torch.bool
        and scales.dtype == torch.float32
        and quant.dtype == torch.float8_e4m3fn
        and quant.shape == (n, 128)
        and all(t.shape == (n,) for t in (owners, groups, active, scales))
        and all(t.is_contiguous() for t in (owners, groups, active, quant, scales))
        and all(
            t.device == cache.device
            for t in (table, owners, groups, active, quant, scales)
        )
    )


def launch(cache, table, owners, groups, active, quant, scales):
    _write[(groups.numel(),)](
        cache,
        table,
        owners,
        groups,
        active,
        quant.view(torch.uint8),
        scales.view(torch.uint8),
        cache.stride(0),
        table.stride(0),
        table.shape[1],
        num_warps=1,
    )


_seen = set()


def try_write(cache, table, owners, groups, active, quant, scales):
    if not cache.is_cuda or not supported(
        cache, table, owners, groups, active, quant, scales
    ):
        return False
    launch(cache, table, owners, groups, active, quant, scales)
    captured = torch.cuda.is_current_stream_capturing()
    if captured not in _seen:
        _seen.add(captured)
        logging.getLogger("vllm").info(
            "HY4 IndexPool packed write slots=%d page_stride=%d capture=%s",
            groups.numel(),
            cache.stride(0),
            captured,
        )
    return True
