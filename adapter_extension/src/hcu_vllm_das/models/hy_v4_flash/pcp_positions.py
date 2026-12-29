# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather M-RoPE coordinates using the PCP batch's actual token positions."""

from vllm.triton_utils import tl, triton


# PCP changes these counts every step. Neither their values nor their
# divisibility affect the block shape, so reuse one kernel across batches.
_BATCH_COUNTS = ("NUM_REQUESTS", "NUM_TOKENS", "PADDED_TOKENS")


@triton.jit(
    do_not_specialize=_BATCH_COUNTS,
    do_not_specialize_on_alignment=_BATCH_COUNTS,
)
def _prepare_positions(
    output,
    output_stride,
    prefill,
    prefill_request_stride,
    prefill_dimension_stride,
    deltas,
    request_ids,
    starts,
    prefill_lengths,
    token_positions,
    NUM_REQUESTS,
    NUM_TOKENS,
    PADDED_TOKENS,
    NUM_DIMS: tl.constexpr,
    BLOCK: tl.constexpr,
    TextFlags=None,
    HAS_TEXT: tl.constexpr = False,
):
    request = tl.program_id(0)
    if request == NUM_REQUESTS:
        for offset in range(NUM_TOKENS, PADDED_TOKENS, BLOCK):
            row = offset + tl.arange(0, BLOCK)
            for dimension in tl.static_range(NUM_DIMS):
                tl.store(output + dimension * output_stride + row, 0,
                         row < PADDED_TOKENS)
    else:
        state_id = tl.load(request_ids + request).to(tl.int64)
        begin = tl.load(starts + request)
        end = tl.load(starts + request + 1)
        prefill_length = tl.load(prefill_lengths + state_id)
        delta = tl.load(deltas + state_id)
        for offset in range(begin, end, BLOCK):
            row = offset + tl.arange(0, BLOCK)
            live = row < end
            position = tl.load(token_positions + row, live, 0).to(tl.int64)
            in_prefill = live & (position < prefill_length)
            if HAS_TEXT:
                in_prefill = tl.where(tl.load(TextFlags + state_id) == 0, in_prefill, False)
            for dimension in tl.static_range(NUM_DIMS):
                coordinate = tl.load(
                    prefill + state_id * prefill_request_stride
                    + dimension * prefill_dimension_stride + position,
                    in_prefill, 0,
                )
                coordinate = tl.where(in_prefill, coordinate, position + delta)
                tl.store(output + dimension * output_stride + row,
                         coordinate, live)


def prepare_pcp_positions(rope_state, batch, req_states):
    output = rope_state.positions
    prefill = rope_state.prefill_positions.gpu
    num_requests = batch.num_reqs
    num_tokens = batch.num_tokens
    padded_tokens = batch.num_tokens_after_padding
    assert batch.pcp is not None
    assert 0 <= num_tokens <= padded_tokens <= rope_state.max_num_tokens
    assert output.shape[0] == rope_state.num_dims
    assert batch.positions.ndim == 1 and batch.positions.numel() >= padded_tokens
    assert batch.idx_mapping.numel() >= num_requests
    assert batch.query_start_loc.numel() >= num_requests + 1
    text_flags = getattr(rope_state, "_hcu_flash_text_flags", None)
    _prepare_positions[(num_requests + 1,)](
        output, output.stride(0), prefill,
        rope_state.num_dims * prefill.stride(0), prefill.stride(0),
        rope_state.prefill_delta.gpu, batch.idx_mapping,
        batch.query_start_loc, req_states.prefill_len.gpu, batch.positions,
        NUM_REQUESTS=num_requests, NUM_TOKENS=num_tokens,
        PADDED_TOKENS=padded_tokens, NUM_DIMS=rope_state.num_dims, BLOCK=256,
        TextFlags=text_flags.gpu if text_flags is not None else None,
        HAS_TEXT=text_flags is not None,
    )
