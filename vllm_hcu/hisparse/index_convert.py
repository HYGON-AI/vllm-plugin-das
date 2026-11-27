# SPDX-License-Identifier: Apache-2.0
"""Batched CPU conversion from request-local positions to physical KV rows."""
from __future__ import annotations

from numbers import Integral

import torch


def logical_to_global_indices(
    topk_indices: torch.Tensor, req_id_per_token: torch.Tensor,
    block_table: torch.Tensor, *, block_size: int, block_stride_rows: int | None = None,
    seq_lens: torch.Tensor | None = None, null_block_id: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int64 global IDs and int32 counts along the last top-k dimension.

    Indices have shape [query_rows, ..., top_k]; request IDs index block-table
    rows. Negative/out-of-range positions or request IDs, null/negative blocks,
    and positions beyond optional sequence lengths produce -1. Stride includes
    inter-block padding and must be at least block_size. No input is modified.
    """
    stride = block_size if block_stride_rows is None else block_stride_rows
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool)
            or not isinstance(stride, Integral) or isinstance(stride, bool)
            or block_size <= 0 or stride < block_size):
        raise ValueError("invalid block size or block stride")
    for tensor in (topk_indices, req_id_per_token, block_table):
        if tensor.device.type != 'cpu' or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("index inputs must be CPU int32/int64 tensors")
    if (topk_indices.ndim < 2 or block_table.ndim != 2 or req_id_per_token.ndim != 1
            or req_id_per_token.numel() != topk_indices.shape[0]):
        raise ValueError("incompatible query/request/block-table shapes")
    if seq_lens is not None:
        if (seq_lens.device.type != 'cpu' or seq_lens.dtype not in (torch.int32, torch.int64)
                or seq_lens.shape != (block_table.shape[0],) or bool((seq_lens < 0).any())):
            raise ValueError("invalid CPU sequence lengths")
    result = torch.full(topk_indices.shape, -1, dtype=torch.int64)
    if not topk_indices.numel() or not block_table.numel():
        return result, (result >= 0).sum(-1, dtype=torch.int32)
    positions = topk_indices.to(torch.int64)
    reqs = req_id_per_token.to(torch.int64).reshape(
        (-1,) + (1,) * (topk_indices.ndim - 1)).expand_as(positions)
    pages = positions.clamp(min=0) // block_size
    valid = ((positions >= 0) & (reqs >= 0) & (reqs < block_table.shape[0])
             & (pages < block_table.shape[1]))
    safe_reqs = reqs.clamp(0, block_table.shape[0] - 1)
    blocks = block_table[safe_reqs, pages.clamp(max=block_table.shape[1] - 1)].to(torch.int64)
    valid &= blocks >= 0
    if null_block_id is not None:
        valid &= blocks != null_block_id
    if seq_lens is not None:
        valid &= positions < seq_lens[safe_reqs]
    offsets = positions.remainder(block_size)[valid]
    selected_blocks = blocks[valid]
    if bool((selected_blocks > (torch.iinfo(torch.int64).max - offsets) // stride).any()):
        raise ValueError("global KV row address would overflow int64")
    result[valid] = selected_blocks * stride + offsets
    return result, valid.sum(-1, dtype=torch.int32)
