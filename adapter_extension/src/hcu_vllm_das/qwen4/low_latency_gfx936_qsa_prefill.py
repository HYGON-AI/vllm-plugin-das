# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 prefill QSA skipping only empty sparse prefix/tail tiles.

Preserves the qualified BF16-PV recurrence and order of all nonempty tiles.
"""
import triton
import triton.language as tl


@triton.jit
def qsa_gfx936_bounded_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FP8: tl.constexpr,
    FIXED_SINGLE_SPLIT: tl.constexpr = False,
    bounds_ptr=None,
    PRECOMPUTED_BOUNDS: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = 0 if FIXED_SINGLE_SPLIT and NUM_SPLITS == 1 else tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits.
    split_tile_start = split_id * NUM_TILES // NUM_SPLITS
    split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    if PRECOMPUTED_BOUNDS:
        split_tile_start = tl.load(bounds_ptr + row * 2) // BLOCK_N
        split_tile_end = (tl.load(bounds_ptr + row * 2 + 1) + BLOCK_N) // BLOCK_N
    else:
        # Inspect only this split's sparse positions. Empty prefix/tail tiles
        # contribute zero to the reference recurrence, so retain every nonempty
        # tile and preserve the order of all useful FP32 updates.
        SCAN: tl.constexpr = triton.next_power_of_2(triton.cdiv(NUM_TILES, NUM_SPLITS) * BLOCK_N)
        scan_cols = split_tile_start * BLOCK_N + tl.arange(0, SCAN)
        scan_values = tl.load(
            indices_ptr + row * stride_indices_row + scan_cols,
            (scan_cols < split_tile_end * BLOCK_N) & (scan_cols < TOPK), -1)
        first_column = tl.min(tl.where(scan_values >= 0, scan_cols, TOPK), 0)
        last_column = tl.max(tl.where(scan_values >= 0, scan_cols, -1), 0)
        split_tile_start = tl.maximum(split_tile_start, first_column // BLOCK_N)
        split_tile_end = tl.minimum(split_tile_end, (last_column + BLOCK_N) // BLOCK_N)
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        if IS_FP8:
            # e4m3 -> Q dtype is exact; keep the QK dot in Q's dtype (an fp8
            # QK dot measured slower and less accurate on the NVIDIA port).
            keys = keys.to(query.dtype)
            # E4M3 cache values are exactly representable in BF16. On gfx936,
            # BF16 PV uses MMAC; the FP16 PV path falls back to scalar FMA.
            # Online probabilities are rounded to BF16 before the FP32 sum.
            values = values.to(query.dtype)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


_const_split_calls = 0


class _FixedSingleSplit:
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            global _const_split_calls
            if kwargs.get("NUM_SPLITS") == 1:
                kwargs["FIXED_SINGLE_SPLIT"] = True
                _const_split_calls += 1
            return qsa_gfx936_bounded_prefill_kernel[grid](*args, **kwargs)
        return launch


fixed_single_split_kernel = _FixedSingleSplit()


def const_split_audit():
    return {"admitted_calls": _const_split_calls,
            "scope": "Eager and graph-capture launches only; replay does not rerun Python counters"}


@triton.jit
def _qsa_gfx936_prefill_index_bounds(
    indices, bounds, row_stride, TOPK: tl.constexpr, SCAN: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, SCAN)
    values = tl.load(indices + row * row_stride + columns, columns < TOPK, -1)
    first = tl.min(tl.where(values >= 0, columns, TOPK), 0)
    last = tl.max(tl.where(values >= 0, columns, -1), 0)
    tl.store(bounds + row * 2, first)
    tl.store(bounds + row * 2 + 1, last)


_precomputed_calls = 0
_precomputed_profiles = {}


class _PrecomputedSingleSplit:
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            global _precomputed_calls
            # Production selection is restricted to qualified large-prefill,
            # single-split BF16 QSA. Keep the established kernel otherwise.
            if kwargs.get("NUM_SPLITS") != 1:
                return qsa_gfx936_bounded_prefill_kernel[grid](*args, **kwargs)
            import torch
            indices = args[3]
            bounds = torch.empty((indices.shape[0], 2), dtype=torch.int32,
                                 device=indices.device)
            _qsa_gfx936_prefill_index_bounds[(indices.shape[0],)](
                indices, bounds, indices.stride(0), TOPK=indices.shape[1],
                SCAN=triton.next_power_of_2(indices.shape[1]), num_warps=4,
            )
            kwargs["bounds_ptr"] = bounds
            kwargs["PRECOMPUTED_BOUNDS"] = True
            _precomputed_calls += 1
            key = (indices.shape[0], kwargs["NUM_QUERY_HEADS"], indices.shape[1],
                   bool(torch.cuda.is_current_stream_capturing()))
            if key in _precomputed_profiles or len(_precomputed_profiles) < 64:
                _precomputed_profiles[key] = _precomputed_profiles.get(key, 0) + 1
            return qsa_gfx936_bounded_prefill_kernel[grid](*args, **kwargs)
        return launch


precomputed_single_split_kernel = _PrecomputedSingleSplit()


def precomputed_bounds_audit():
    return {"admitted_calls": _precomputed_calls,
            "profiles": [{"rows": k[0], "query_heads": k[1], "topk": k[2],
                          "capture": k[3], "calls": v}
                         for k, v in _precomputed_profiles.items()],
            "scope": "Eager and graph-capture Python dispatch; replay does not rerun counters"}
