# SPDX-License-Identifier: Apache-2.0
"""Map the consumed columns directly into disposable FlashMLA indices."""

import triton
import triton.language as tl


@triton.jit
def _ep8_mla_slots(
    keys,
    owners,
    pages,
    slots,
    requests,
    page_count,
    row_stride,
    P: tl.constexpr,
    STEP: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    t = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    tok = tl.load(keys + 2048 * t + cols)
    owner = tl.load(owners + t)
    block = tok // P
    active = (owner >= 0) & (owner < requests) & (tok >= 0) & (block < page_count)
    physical = tl.load(pages + row_stride * owner + block, active, other=0)
    # A zero in the page table does not cancel a valid logical key.
    result = physical * STEP + (tok & (P - 1))
    tl.store(slots + t * K + cols, tl.where(active, result, -1))


def map_slots(keys, owners, pages, block, stride, width):
    import torch

    m = keys.shape[0]
    if not (
        keys.shape == (m, 2048)
        and m in range(6, 49, 6)
        and keys.is_contiguous()
        and owners.shape == (m,)
        and owners.is_contiguous()
        and pages.ndim == 2
        and pages.stride(1) == 1
        and pages.stride(0) >= pages.shape[1]
        and keys.device == owners.device == pages.device
        and keys.is_cuda
        and keys.dtype == owners.dtype == pages.dtype == torch.int32
        and width in (512, 2048)
        and block in (64, 128, 256)
        and stride >= block
        and stride % 64 == 0
    ):
        raise ValueError("Invalid EP8 layout")
    out = keys.new_empty((1, m, width))
    tile = width
    _ep8_mla_slots[(m, width // tile)](
        keys,
        owners,
        pages,
        out,
        pages.shape[0],
        pages.shape[1],
        pages.stride(0),
        P=block,
        STEP=stride,
        K=width,
        TILE=tile,
        num_warps=4,
    )
    return out
