# SPDX-License-Identifier: Apache-2.0
"""Preserve a sparse attention prefix when the kernel consumes sentinel indices."""

import torch


def mask_prefill_index_prefix(indices, lengths):
    """Return private indices with every position outside its active prefix -1.

    Preserve order, duplicates and invalid entries inside the prefix. Never
    sort or update Core-owned indices, or read device lengths back to Python.
    """
    if (indices.ndim != 3 or indices.shape[1] != 1
            or lengths.ndim != 1 or lengths.shape[0] != indices.shape[0]
            or indices.dtype != torch.int32 or lengths.dtype != torch.int32
            or indices.device != lengths.device):
        raise ValueError('Sparse prefill needs int32 [rows,1,topk] indices and matching lengths')
    columns = torch.arange(indices.shape[-1], device=indices.device)
    return torch.where(columns[None, None, :] < lengths[:, None, None], indices, -1)
