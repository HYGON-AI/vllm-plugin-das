# SPDX-License-Identifier: Apache-2.0
"""Opt-in, single-launch staging for K3's all-speculative decode metadata.

Refresh the builder's own capture-stable buffers. Mixed batches, capture,
and unsupported layouts continue through the upstream metadata builder.
"""
from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm_hcu.platforms import envs as henvs

logger = init_logger("vllm.hcu.k3_decode_metadata")


def decode_shape(builder, common, draft_tokens_cpu):
    if (not builder.use_spec_decode or not builder.use_full_cuda_graph
            or draft_tokens_cpu is None or draft_tokens_cpu.device.type != "cpu"
            or draft_tokens_cpu.ndim != 1 or common.query_start_loc_cpu.ndim != 1
            or common.query_start_loc_cpu.device.type != "cpu"
            or builder.vllm_config.cache_config.mamba_cache_mode != "align"
            or builder.kv_cache_spec.num_speculative_blocks != builder.num_spec):
        return None
    rows = common.num_reqs
    if (rows < 1 or draft_tokens_cpu.numel() != rows
            or common.query_start_loc_cpu.numel() != rows + 1):
        return None
    drafts = draft_tokens_cpu.tolist()
    offsets = common.query_start_loc_cpu.tolist()
    active = 0
    while active < rows and drafts[active] >= 0:
        active += 1
    if (active == 0 or any(n >= 0 for n in drafts[active:])
            or sum(drafts[:active]) <= 0 or offsets[0] != 0):
        return None
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    width = builder.num_spec + 1
    if (any(n < 1 or n > width for n in lengths[:active])
            or any(n != 0 for n in lengths[active:])):
        return None
    tokens = offsets[-1]
    if (rows > builder.decode_cudagraph_max_bs
            or tokens > builder.decode_cudagraph_max_bs):
        return None
    return active, tokens


@triton.jit(do_not_specialize=["ROWS", "ACTIVE", "TOKENS"])
def _stage_decode(
    table, seq_lens, query_start, accepted,
    state_out, masks_out, query_out, accepted_out, tokens_out,
    TABLE_ROW: tl.constexpr, TABLE_COL: tl.constexpr,
    ROWS, ACTIVE, TOKENS,
    WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    row, column = i // WIDTH, i % WIDTH
    seq = tl.load(seq_lens + row, mask=row < ACTIVE, other=0).to(tl.int64)
    first = tl.maximum((seq - 1) // PAGE_SIZE, 0)
    index = tl.load(table + row * TABLE_ROW + (first + column) * TABLE_COL,
                    mask=row < ACTIVE, other=0)
    tl.store(state_out + i, index, mask=i < ROWS * WIDTH)
    tl.store(masks_out + i, i < ACTIVE, mask=i < ROWS)
    count = tl.load(accepted + i, mask=i < ACTIVE, other=1)
    tl.store(accepted_out + i, count, mask=i < ROWS)
    end = tl.load(query_start + ACTIVE)
    query = tl.load(query_start + i, mask=i <= ACTIVE, other=0)
    tl.store(query_out + i, tl.where(i <= ACTIVE, query, end), mask=i <= ROWS)
    tl.store(tokens_out + i, i, mask=i < TOKENS)


def try_build(builder, common, accepted, draft_tokens_cpu):
    if not henvs.optional_custom_op_enabled():
        return None
    shape = decode_shape(builder, common, draft_tokens_cpu)
    if shape is None or accepted is None or not common.block_table_tensor.is_cuda:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if (common.block_table_tensor.dtype != torch.int32
            or not accepted.is_cuda or not common.seq_lens.is_cuda
            or not common.query_start_loc.is_cuda
            or accepted.ndim != 1 or accepted.stride(0) != 1
            or accepted.numel() != common.num_reqs
            or common.seq_lens.ndim != 1 or common.seq_lens.stride(0) != 1
            or common.query_start_loc.ndim != 1
            or common.query_start_loc.stride(0) != 1):
        return None
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    active, tokens = shape
    rows = common.num_reqs
    width = builder.num_spec + 1
    _stage_decode[(1,)](
        common.block_table_tensor, common.seq_lens, common.query_start_loc, accepted,
        builder.spec_state_indices_tensor, builder.spec_sequence_masks,
        builder.spec_query_start_loc, builder.num_accepted_tokens,
        builder.spec_token_indx,
        TABLE_ROW=common.block_table_tensor.stride(0),
        TABLE_COL=common.block_table_tensor.stride(1), ROWS=rows,
        ACTIVE=active, TOKENS=tokens, WIDTH=width,
        PAGE_SIZE=builder.kv_cache_spec.block_size,
        # Keep one compiled launch geometry across request-count changes. The
        # full scratch capacity bounds every shape admitted by decode_shape.
        BLOCK=triton.next_power_of_2(max(
            builder.decode_cudagraph_max_bs * width,
            builder.decode_cudagraph_max_bs + 1)),
        num_warps=4,
    )
    logger.info_once("Kimi K3 fused decode metadata staging engaged")
    return GDNAttentionMetadata(
        num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
        num_spec_decodes=active, num_spec_decode_tokens=tokens,
        num_actual_tokens=common.num_actual_tokens,
        spec_state_indices_tensor=builder.spec_state_indices_tensor[:rows],
        spec_sequence_masks=builder.spec_sequence_masks[:rows],
        spec_query_start_loc=builder.spec_query_start_loc[:rows + 1],
        spec_token_indx=builder.spec_token_indx[:tokens],
        non_spec_token_indx=builder.non_spec_token_indx[:0],
        num_accepted_tokens=builder.num_accepted_tokens[:rows],
    )
