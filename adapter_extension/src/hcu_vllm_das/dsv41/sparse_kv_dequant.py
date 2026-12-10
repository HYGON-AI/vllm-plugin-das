# SPDX-License-Identifier: Apache-2.0
"""LightOp sparse-TopK and paged compressed-KV dequantization for DSV4.1 prefill."""
from __future__ import annotations

from functools import cache
import os

import torch
from vllm.triton_utils import tl, triton

SPARSE_ENV = 'VLLM_HCU_DSV41_SPARSE_KV_DEQUANT'
MIN_ROWS_ENV = 'VLLM_HCU_DSV41_SPARSE_KV_MIN_ROWS'
PAD_SMALL_Q_ENV = 'VLLM_HCU_DSV41_SPARSE_KV_PAD_SMALL_Q'
PAGED_ENV = 'VLLM_HCU_DSV41_PAGED_KV_DEQUANT'
PAGED_MIN_ROWS_ENV = 'VLLM_HCU_DSV41_PAGED_KV_MIN_ROWS'

DEFAULT_MIN_ROWS = 24576
DEFAULT_PAGED_MIN_ROWS = 32768
_MAX_INT32 = 2**31 - 1
_PAGED_BLOCK_SIZES = (2, 64, 256)


@cache
def _load_ops():
    sparse = None
    paged = None
    try:
        from lightop.kvcache import topk_workspace
        sparse_fn = getattr(topk_workspace, 'dsv4_dequantize_sparse_topk_out', None)
        get_native = getattr(topk_workspace, '_get_workspace_native', None)
        workspace_native = get_native() if callable(get_native) else None
        if callable(sparse_fn) and callable(
            getattr(workspace_native, 'dsv4_dequantize_sparse_topk_out', None)
        ):
            sparse = sparse_fn
    except Exception:
        sparse = None

    try:
        from lightop.kvcache import dequantize_k_cache_paged
        paged_fn = getattr(dequantize_k_cache_paged, 'dsv4_dequantize_k_cache_paged_out', None)
        paged_native = getattr(dequantize_k_cache_paged, 'lightop_native', None)
        if callable(paged_fn) and callable(
            getattr(paged_native, 'dsv4_dequantize_k_cache_paged_out', None)
        ):
            paged = paged_fn
    except Exception:
        paged = None

    return sparse, paged


@cache
def _supported_sparse_device(device_index: int) -> bool:
    if torch.version.hip is None:
        return False
    arch = torch.cuda.get_device_properties(device_index).gcnArchName.split(':', 1)[0]
    return arch in ('gfx936', 'gfx938')


def sparse_dequant_enabled() -> bool:
    if os.environ.get(SPARSE_ENV, '1') != '1':
        return False
    sparse_op, _ = _load_ops()
    return sparse_op is not None


def sparse_pad_small_q_enabled() -> bool:
    return os.environ.get(PAD_SMALL_Q_ENV, '1') == '1'


def paged_dequant_enabled() -> bool:
    if os.environ.get(PAGED_ENV, '1') != '1':
        return False
    _, paged_op = _load_ops()
    return paged_op is not None


def sparse_min_rows() -> int:
    raw = os.environ.get(MIN_ROWS_ENV)
    if raw is None:
        return DEFAULT_MIN_ROWS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MIN_ROWS


@triton.jit
def _build_full_ids_kernel(
    ids,
    lengths,
    table,
    total_rows,
    chunk_stride,
    table_stride,
    max_len,
    page_size: tl.constexpr,
    fill_value: tl.constexpr,
    tile: tl.constexpr,
):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    in_bounds = index < total_rows
    batch = index // chunk_stride
    row = index % chunk_stride
    seq_len = tl.minimum(tl.load(lengths + batch, in_bounds, other=0), max_len)
    live = in_bounds & (row < seq_len)
    page = tl.load(table + batch.to(tl.int64) * table_stride + row // page_size, live, other=0)
    tl.store(ids + index, tl.where(live, page * page_size + row % page_size, fill_value), in_bounds)


def _as_cache_2d(cache: torch.Tensor, page_size: int) -> torch.Tensor | None:
    if (not cache.is_cuda or cache.dtype != torch.uint8 or cache.ndim != 3
            or cache.shape[0] <= 0 or cache.shape[1] != page_size or cache.shape[2] != 584
            or cache.stride(2) != 1 or cache.stride(1) != 584
            or cache.stride(0) < page_size * 584 or cache.stride(0) % 4 != 0
            or cache.data_ptr() % 4 != 0):
        return None
    bytes_per_page = cache.stride(0)
    if bytes_per_page == page_size * 584:
        return cache.view(cache.shape[0], bytes_per_page)
    needed = cache.storage_offset() + cache.shape[0] * bytes_per_page
    if cache.untyped_storage().nbytes() < needed:
        return None
    return cache.as_strided((cache.shape[0], bytes_per_page), (bytes_per_page, 1))


def _validate_common(
    out: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_gather_len: int | None,
) -> tuple[torch.Tensor, int] | None:
    if (max_gather_len is None or max_gather_len <= 0 or block_size <= 0
            or not cache.is_cuda or torch.cuda.is_current_stream_capturing()):
        return None
    cache_2d = _as_cache_2d(cache, block_size)
    if cache_2d is None or cache.shape[0] > _MAX_INT32 // block_size:
        return None
    if (seq_lens.ndim != 1 or seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous()
            or seq_lens.numel() <= 0 or seq_lens.device != cache.device):
        return None
    chunk_size = seq_lens.numel()
    if (out.ndim != 3 or out.dtype != torch.bfloat16 or out.device != cache.device
            or out.shape[0] != chunk_size or out.shape[2] != 512
            or out.stride(2) != 1 or out.stride(1) != 512
            or out.shape[1] < max_gather_len
            or (chunk_size > 1 and out.stride(0) != out.shape[1] * 512)):
        return None
    if (block_table.ndim != 2 or block_table.dtype != torch.int32
            or block_table.stride(1) != 1 or block_table.device != cache.device
            or block_table.shape[0] < chunk_size
            or block_table.shape[1] * block_size < max_gather_len):
        return None
    total_rows = (chunk_size - 1) * out.shape[1] + max_gather_len
    if total_rows <= 0 or total_rows > _MAX_INT32:
        return None
    return cache_2d, total_rows


def can_defer_sparse_dequant(
    out: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_gather_len: int | None,
    *,
    min_rows: int | None = None,
) -> bool:
    if not sparse_dequant_enabled():
        return False
    validated = _validate_common(out, cache, seq_lens, block_table, block_size, max_gather_len)
    if validated is None:
        return False
    _, total_rows = validated
    threshold = sparse_min_rows() if min_rows is None else min_rows
    if total_rows < threshold:
        return False
    return _supported_sparse_device(cache.device.index)


def _build_full_ids(
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    total_rows: int,
    chunk_stride: int,
    max_gather_len: int,
    block_size: int,
    fill_value: int,
) -> torch.Tensor:
    full_ids = torch.empty((total_rows,), dtype=torch.int32, device=seq_lens.device)
    _build_full_ids_kernel[(triton.cdiv(total_rows, 256),)](
        full_ids,
        seq_lens,
        block_table,
        total_rows,
        chunk_stride,
        block_table.stride(0),
        max_gather_len,
        page_size=block_size,
        fill_value=fill_value,
        tile=256,
    )
    return full_ids


def try_sparse_dequant_compressed(
    out: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_gather_len: int | None,
    combined_indices: torch.Tensor,
    combined_lens: torch.Tensor,
    topk: int,
    *,
    min_rows: int | None = None,
) -> bool:
    if not sparse_dequant_enabled():
        return False
    sparse_op, _ = _load_ops()
    if sparse_op is None:
        return False
    validated = _validate_common(out, cache, seq_lens, block_table, block_size, max_gather_len)
    if validated is None:
        return False
    cache_2d, total_rows = validated
    threshold = sparse_min_rows() if min_rows is None else min_rows
    if total_rows < threshold or not _supported_sparse_device(cache.device.index):
        return False
    if (combined_indices.ndim != 2 or combined_indices.dtype != torch.int32
            or combined_indices.stride(1) != 1 or combined_indices.device != cache.device
            or combined_lens.ndim != 1 or combined_lens.dtype != torch.int32
            or not combined_lens.is_contiguous() or combined_lens.device != cache.device
            or combined_lens.shape[0] != combined_indices.shape[0]):
        return False
    num_queries, width = combined_indices.shape
    if (num_queries <= 0 or num_queries > _MAX_INT32
            or width <= 0 or width > _MAX_INT32
            or topk <= 0 or topk > width):
        return False
    sparse_indices = combined_indices
    sparse_lens = combined_lens
    try:
        if total_rows > num_queries * topk:
            if not sparse_pad_small_q_enabled():
                return False
            padded_queries = (total_rows + topk - 1) // topk
            if padded_queries <= num_queries or padded_queries > _MAX_INT32:
                return False
            # Native dsv4_mark_bitmap_* skips rows whose length is 0 without reading
            # indices or updating selected_rows, so zero-length padding satisfies
            # the native n <= q * topk check without altering selection semantics.
            padded_indices = torch.empty(
                (padded_queries, width),
                dtype=combined_indices.dtype,
                device=combined_indices.device,
            )
            padded_indices[:num_queries].copy_(combined_indices)
            padded_lens = torch.zeros(
                (padded_queries,),
                dtype=combined_lens.dtype,
                device=combined_lens.device,
            )
            padded_lens[:num_queries].copy_(combined_lens)
            sparse_indices = padded_indices
            sparse_lens = padded_lens
        # Fill inactive/SWA slots with physical token 0 so any in-range SWA index
        # in a multi-request chunk stays in-bounds before SWA gather overwrites it.
        full_ids = _build_full_ids(
            seq_lens, block_table, total_rows, out.shape[1], max_gather_len, block_size, 0
        )
        out_flat = out.view(-1, 1, 512)[:total_rows]
        # LightOp also allocates its sparse selection workspace before launch.
        sparse_op(
            cache_2d,
            full_ids,
            sparse_indices,
            sparse_lens,
            out_flat,
            topk,
            block_size,
            fp8_fnuz=False,
        )
    except torch.OutOfMemoryError:
        # The caller can still gather directly into its existing output buffer.
        return False
    return True


def paged_min_rows() -> int:
    raw = os.environ.get(PAGED_MIN_ROWS_ENV)
    if raw is None:
        return DEFAULT_PAGED_MIN_ROWS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_PAGED_MIN_ROWS


def try_paged_dequant_compressed(
    out: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    max_gather_len: int | None,
    *,
    min_rows: int | None = None,
) -> bool:
    if not paged_dequant_enabled() or block_size not in _PAGED_BLOCK_SIZES:
        return False
    _, paged_op = _load_ops()
    if paged_op is None:
        return False
    if seq_lens.numel() != 1:
        return False
    validated = _validate_common(out, cache, seq_lens, block_table, block_size, max_gather_len)
    if validated is None:
        return False
    cache_2d, total_rows = validated
    threshold = paged_min_rows() if min_rows is None else min_rows
    if total_rows < threshold:
        return False
    try:
        full_ids = _build_full_ids(
            seq_lens, block_table, total_rows, out.shape[1], max_gather_len, block_size, -1
        )
    except torch.OutOfMemoryError:
        return False
    out_flat = out.view(-1, 1, 512)[:total_rows]
    paged_op(cache_2d, full_ids, out_flat, block_size)
    return True
