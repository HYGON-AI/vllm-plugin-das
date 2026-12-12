# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Guard the existing Triton segment reducer against graph-padded tokens."""

import triton
import triton.language as tl
from vllm.v1.attention.ops.triton_unified_attention import reduce_segments as _core_reduce


@triton.jit
def reduce_active_segments(
    output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr, seq_lens_ptr,
    num_seqs, num_query_heads: tl.constexpr, out_scale_inv,
    output_stride_0: tl.int64, output_stride_1: tl.int64,
    block_table_stride: tl.int64, TILE_SIZE: tl.constexpr, HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr, query_start_len_ptr, BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr, USE_FP8: tl.constexpr,
):
    # A graph can replay fewer live tokens than its captured tensor capacity.
    if tl.program_id(0) < tl.load(query_start_len_ptr + num_seqs):
        _core_reduce(
            output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr, seq_lens_ptr,
            num_seqs, num_query_heads, out_scale_inv, output_stride_0,
            output_stride_1, block_table_stride, TILE_SIZE, HEAD_SIZE,
            HEAD_SIZE_PADDED, query_start_len_ptr, BLOCK_Q, NUM_SEGMENTS_PER_SEQ,
            USE_FP8,
        )
