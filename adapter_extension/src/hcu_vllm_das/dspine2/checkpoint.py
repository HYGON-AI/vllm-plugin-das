# SPDX-License-Identifier: Apache-2.0
"""Align QSA's speculative ring with HCU internal prefill checkpoints."""

from functools import wraps
import logging
from math import lcm

from . import is_dspine2

logger = logging.getLogger(f"vllm.{__name__}")


def _page_size(config, alignment):
    cache = config.cache_config
    size = cache.block_size
    spec = config.speculative_config
    if (
        not alignment
        or cache.mamba_cache_mode != "align"
        or not is_dspine2(spec)
        or spec.method != "dflash"
    ):
        return size
    # QSA holds the open compression group plus every unverified draft row.
    ratio = config.model_config.hf_text_config.indexer_compress_ratio
    span = ratio + spec.num_speculative_tokens
    capacity = (span + ratio - 1) // ratio * ratio
    multiple = lcm(alignment, capacity, cache.prefix_match_unit or 1)
    return (size + multiple - 1) // multiple * multiple


def install(platform):
    """Keep Core's byte sizing and validation, including Mamba padding."""
    original = platform._align_hybrid_block_size.__func__
    if getattr(original, "_das_dspine2_checkpoint", False):
        return

    @wraps(original)
    def align(cls, vllm_config, backend_cls):
        original(cls, vllm_config, backend_cls)
        if not is_dspine2(vllm_config.speculative_config):
            return
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_prefill_checkpoint_alignment,
        )

        cache = vllm_config.cache_config
        alignment = get_mamba_prefill_checkpoint_alignment(vllm_config)
        size = _page_size(vllm_config, alignment)
        if size == cache.block_size:
            return
        logger.info(
            "DSpine2 checkpoint and QSA page alignment: %d -> %d",
            cache.block_size,
            size,
        )
        cache.block_size = size
        # Re-run the native sizing pass so the physical byte stride matches
        # the new page size. Do not change the kernel's checkpoint offset grid.
        original(cls, vllm_config, backend_cls)

    align._das_dspine2_checkpoint = True
    platform._align_hybrid_block_size = classmethod(align)


def protect_junction(manager, requests):
    """Prioritize the exact chunk-end state over a transient interior export."""
    reserve = manager.get_num_blocks_to_allocate

    @wraps(reserve)
    def count(
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        request = requests.get(request_id)
        # With non-sparse retention Core passes prefill_end=0 and may plan
        # an internal checkpoint one hash unit before the junction. Its
        # publication path would mask the actual chunk-end checkpoint.
        if (
            request is not None
            and not prefill_end
            and num_tokens_main_model == request.shared_prefix_boundary
            and num_tokens_main_model % manager.block_size
            and num_tokens_main_model < request.num_prompt_tokens
        ):
            prefill_end = request.num_prompt_tokens
        return reserve(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )

    manager.get_num_blocks_to_allocate = count


def prefer_whole_suffix(scheduler):
    """Defer a small first fragment once when an idle batch can finish it."""
    config = scheduler.scheduler_config
    if config.long_prefill_token_threshold or scheduler.num_prefill_lookahead > 1:
        return
    draft = scheduler.vllm_config.speculative_config
    capacity = min(
        scheduler.max_num_scheduled_tokens,
        config.max_num_batched_tokens - draft.max_num_new_slots_for_drafting,
    )
    split = scheduler._mamba_block_aligned_split

    @wraps(split)
    def choose(
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        local = num_new_local_computed_tokens
        n = split(request, num_new_tokens, local, num_external_computed_tokens)
        remaining = request.num_prompt_tokens - local
        if (
            0 < n < scheduler.cache_config.block_size
            and local > 0
            and not num_external_computed_tokens
            and not request.num_computed_tokens
            and request.num_tokens == request.num_prompt_tokens
            and not request.shared_prefix_boundary
            and not request.mm_features
            and request.prompt_embeds is None
            and request.lora_request is None
            and capacity // 2 < remaining <= capacity
            and num_new_tokens < remaining
            and not getattr(request, "_das_deferred_suffix", False)
            and split(request, remaining, local, 0) == remaining
        ):
            # Returning zero leaves the waiting head queued. Never let a
            # second deferral stall this request under a smaller live budget.
            request._das_deferred_suffix = True
            return 0
        return n

    scheduler._mamba_block_aligned_split = choose
    logger.info("DSpine2 whole-suffix prefill enabled (capacity=%d)", capacity)
