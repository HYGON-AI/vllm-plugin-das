# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PR #67262 scheduler checkpoint policy; scheduler transport stays native."""
from __future__ import annotations
from .interface import get_reusable_prefix_length, is_mamba_prefill_checkpoint_valid

def mamba_block_aligned_split(
    self,
    request: Request,
    num_new_tokens: int,
    num_new_local_computed_tokens: int = 0,
    num_external_computed_tokens: int = 0,
) -> int:
    """Clip a prefill chunk so it ends where Mamba state must be cached.

    With prefix caching, reusable SSM states are materialized at block
    boundaries, plus mandatory early stops (the prompt's partial-tail hash
    boundary, a detected shared-prefix junction). If a block is larger
    than the configured prefill chunk limit, intermediate chunks keep
    private running state until they reach the next cacheable position.
    """
    start = (
        request.num_computed_tokens
        + num_new_local_computed_tokens
        + num_external_computed_tokens
    )
    # Split only during prefill: `request.num_tokens - 1` extends this to
    # resumed requests replaying their output tokens.
    prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
    if start >= prefill_end:
        return num_new_tokens

    block_size = getattr(self, '_vllm_hcu_mamba_block_size', self.cache_config.block_size)
    ckpt_block_size = (
        self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
    )
    last_cache_position = get_reusable_prefix_length(
        request.num_tokens,
        num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        alignment_tokens=block_size,
    )

    end = start + num_new_tokens
    checkpoint_position = get_reusable_prefix_length(
        prefill_end,
        num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        alignment_tokens=ckpt_block_size,
    )
    use_internal_checkpoint = (
        self.mamba_has_prefill_checkpoint_blocks
        and end >= prefill_end
        and is_mamba_prefill_checkpoint_valid(
            query_start=start,
            query_end=end,
            checkpoint_position=checkpoint_position,
            hash_block_size=self.hash_block_size,
            mamba_block_size=block_size,
            checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
        )
    )
    if use_internal_checkpoint:
        last_cache_position = 0
    # Invariant: slot p holds the state after exactly (p + 1) * block_size
    # tokens. State is written at chunk ends, so chunk ends must be block
    # aligned. Exempt: the prompt's last chunk, whose slot decode advances
    # to the boundary. A block too wide for one chunk advances sub-block
    # and re-aligns at the next boundary.
    if end < prefill_end:
        max_prefill_tokens = self.max_num_scheduled_tokens
        long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
        if long_prefill_threshold > 0:
            max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
        aligned_end = end // block_size * block_size
        if aligned_end > start or block_size <= max_prefill_tokens:
            end = aligned_end

    next_block_boundary = (start // block_size + 1) * block_size
    tail_boundary = (
        get_reusable_prefix_length(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=self.hash_block_size,
        )
        if self.mamba_partial_cache_hit and not use_internal_checkpoint
        else 0
    )
    junction = request.shared_prefix_boundary
    # Floored to the block grid: a sub-block junction's state is not
    # separately cacheable, and a chunk starting mid-block must still stop
    # at the block boundary.
    block_floored = junction // block_size * block_size
    # Past the prompt the manager writes nothing, so fall back to the
    # block-floored stop rather than dropping it: a resumed request replaying
    # output tokens can still observe a junction there.
    junction_stop = (
        junction
        if self.mamba_shared_prefix_checkpoint
        and junction <= request.num_prompt_tokens
        else block_floored
    )
    stops = (
        # Same invariant: a chunk starting mid-block stops at the boundary
        # rather than running past it.
        next_block_boundary
        if start % block_size != 0 and not use_internal_checkpoint
        else 0,
        # Never run past the last cacheable block boundary mid-chunk.
        last_cache_position,
        # Stop at the prompt checkpoint unless the backend saves it internally.
        tail_boundary
        if last_cache_position < tail_boundary < request.num_prompt_tokens
        else 0,
        # Marconi shared-prefix junction: cache its state so sibling
        # requests sharing the prefix can reuse it.
        junction_stop if start < junction < end else 0,
    )
    # Stop at the earliest mandatory position strictly inside the chunk.
    end = min((s for s in stops if start < s < end), default=end)
    return max(end - start, 0)
