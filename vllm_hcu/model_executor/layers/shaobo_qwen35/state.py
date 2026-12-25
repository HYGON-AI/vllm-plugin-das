# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather masked FP32 prefill states and scatter the chunk result."""

import torch
import triton
import triton.language as tl

_SIZE = 48 * 128 * 128


@triton.jit
def _copy_state(
    pool,
    slots,
    active,
    values,
    pool_stride,
    value_stride,
    capacity,
    WRITE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    target = pool + slot * pool_stride + col
    packed = values + row.to(tl.int64) * value_stride + col
    if WRITE:
        tl.store(target, tl.load(packed), valid)
    else:
        tl.store(packed, tl.load(target, valid & tl.load(active + row), 0.0))


def _layout(t):
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.shape[1:] == (48, 128, 128)
        and t.stride()[1:] == (16384, 128, 1)
        and t.stride(0) >= _SIZE
    )


def supported(pool, slots, active, count, *, tuned=False):
    return (
        (1 if tuned else 16) <= count <= 64
        and slots is not None
        and active is not None
        and slots.shape == active.shape == (count,)
        and slots.dtype in (torch.int32, torch.int64)
        and active.dtype == torch.bool
        and slots.is_contiguous()
        and active.is_contiguous()
        and slots.device == active.device == pool.device
        and _layout(pool)
    )


def gather(pool, slots, active):
    values = pool.new_empty((slots.numel(), *pool.shape[1:]))
    _copy_state[(slots.numel(), _SIZE // 2048)](
        pool,
        slots,
        active,
        values,
        pool.stride(0),
        values.stride(0),
        pool.size(0),
        False,
        2048,
        num_warps=4,
    )
    return values


def scatter(pool, slots, values):
    # The metadata builder assigns distinct physical slots. As in indexed
    # assignment, the initial-state mask does not gate the final write.
    if not (
        _layout(values)
        and values.size(0) == slots.numel()
        and values.device == pool.device
    ):
        pool[slots] = values.to(pool.dtype)
        return
    _copy_state[(slots.numel(), _SIZE // 4096)](
        pool,
        slots,
        None,
        values,
        pool.stride(0),
        values.stride(0),
        pool.size(0),
        True,
        4096,
        num_warps=4,
    )
