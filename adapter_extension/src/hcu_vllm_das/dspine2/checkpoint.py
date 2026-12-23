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
