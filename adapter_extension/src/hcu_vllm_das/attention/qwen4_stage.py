# SPDX-License-Identifier: Apache-2.0
"""Gather active QSA pages for mixed and prefill batches."""

from vllm.triton_utils import tl, triton


@triton.jit
def _stage_rows(src, dst, table, changed, stride, columns,
                PAGE: tl.constexpr, LANES: tl.constexpr):
    req = tl.program_id(0)
    column = tl.program_id(1)
    idx = req * tl.num_programs(1) + column
    if not tl.load(changed + idx):
        return
    page = tl.load(table + req * stride + column).to(tl.int64)
    target = (req * columns + column).to(tl.int64)
    offsets = tl.arange(0, 1024)
    for i in range(tl.program_id(2), PAGE, LANES):
        data = tl.load(src + (page * PAGE + i) * 1024 + offsets)
        tl.store(dst + (target * PAGE + i) * 1024 + offsets, data)


def stage_rows(src, dst, table, changed, page, columns):
    lanes = 32
    grid = (table.shape[0], table.shape[1], lanes)
    _stage_rows[grid](src, dst, table, changed.contiguous(), table.stride(0),
                      columns, page, lanes)
