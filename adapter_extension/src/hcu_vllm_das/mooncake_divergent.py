# SPDX-License-Identifier: Apache-2.0
"""Request-scoped hybrid hits for Qwen4 Mooncake consumers on vLLM 0.33."""

from functools import wraps
import logging

from .environment import _MASTER_SWITCH, _flag
from .first_token import handoff_params

logger = logging.getLogger(f"vllm.{__name__}")


def _supported_layout(coord, *, dspine2=False):
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        FullAttentionSpec,
        MambaSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    cfg = coord.kv_cache_config
    page = coord.scheduler_block_size
    dense = getattr(coord, "full_attention_group_id", None)
    if (
        dense is None
        or (not dspine2 and dense not in coord.drop_eagle_group_ids)
        or (coord.enable_partial_hash_hits and not dspine2)
        or coord.num_reprefillable_tokens
        or len(cfg.transfer_group_ids) != len(cfg.kv_cache_groups)
    ):
        return False

    # DMTP's proof page leaves at least one complete page for the remote
    # suffix. Every non-dense group must be restorable within that suffix.
    for i, group in enumerate(cfg.kv_cache_groups):
        spec = group.kv_cache_spec
        if isinstance(spec, CircularBufferSpec):
            continue  # always private and transferred in full
        if spec.block_size != page:
            return False
        if i == dense:
            if not isinstance(spec, FullAttentionSpec if dspine2 else MLAAttentionSpec):
                return False
        elif isinstance(spec, MambaSpec):
            if spec.mamba_cache_mode != "align":
                return False
        elif isinstance(spec, SlidingWindowSpec):
            if spec.sliding_window - 1 + spec.extra_retained_tokens > page:
                return False
        else:
            return False
    return cfg.has_mamba_layers


def _eligible(request):
    params = request.kv_transfer_params
    if (
        not params
        or not params.get("do_remote_prefill")
        or not getattr(request, "_hcu_first_token_seeded", False)
        or request.num_preemptions
        or request.num_computed_tokens
        or request.num_tokens != request.num_prompt_tokens + 1
        or request.skip_reading_prefix_cache
        or request.mm_features
        or request.prompt_embeds is not None
        or request.lora_request is not None
        or not all(
            params.get(k)
            for k in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        )
    ):
        return False
    # Mooncake's on_new_request already validated the seed and prompt length.
    handoff = handoff_params(params)
    return handoff is not None and not handoff.get("release_only")


def _configure(scheduler):
    from .dspine2 import is_dspine2
    from .qwen4_dmtp import _has_native_mtp_prefix

    config = scheduler.vllm_config
    kv = config.kv_transfer_config
    pc = config.parallel_config
    sp = config.speculative_config
    dspine2 = (
        getattr(sp, "method", None) == "dflash"
        and is_dspine2(sp)
        and sp.num_speculative_tokens == 7
    )
    if (
        kv is None
        or kv.kv_role != "kv_consumer"
        or kv.kv_connector != "MooncakeConnector"
        or sp is None
        or not (dspine2 or _has_native_mtp_prefix(sp))
        or not config.cache_config.enable_prefix_caching
        or (
            not dspine2
            and getattr(config.model_config.hf_text_config, "mtp_num_hidden_layers", 0) != 1
        )
        or pc.tensor_parallel_size != 1
        or pc.pipeline_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or pc.decode_context_parallel_size != 1
        or scheduler.aux_output_connector is not None
    ):
        return

    cache = scheduler.kv_cache_manager
    coord = cache.coordinator
    if not _supported_layout(coord, dspine2=dspine2):
        logger.warning(
            "Mooncake Qwen4 independent hits disabled for layout %s",
            [type(g.kv_cache_spec).__name__ for g in coord.kv_cache_config.kv_cache_groups],
        )
        return

    # A connector-wide capability would affect producer repair and local
    # retries. Choose Core's connector lookup only for a validated remote load.
    original = scheduler._get_local_prefix_cache_hit
    page = coord.scheduler_block_size

    @wraps(original)
    def lookup(request, max_cache_hit_length=None):
        # With the proof page reserved, a prompt shorter than two pages
        # cannot reuse even one complete page. Keep short traffic untouched.
        if request.num_prompt_tokens >= 2 * page and _eligible(request):
            limit = max_cache_hit_length
            if dspine2:
                # No native draft KV and no Eagle proof-page drop. Keep a
                # full remote suffix for the sliding window and recurrent state.
                cap = request.num_prompt_tokens - page
                limit = cap if limit is None else min(limit, cap)
                limit = limit // page * page
            result = cache.get_computed_blocks_for_connector(request, limit)
            hit = result[1]
            if hit % page == 0 and request.num_prompt_tokens - hit >= page:
                return result
        return original(request, max_cache_hit_length)

    scheduler._get_local_prefix_cache_hit = lookup
    logger.info(
        "Mooncake %s independent hits active on consumer, page=%d",
        "DSpine2" if dspine2 else "DMTP", page,
    )


def install():
    if not _flag(_MASTER_SWITCH, default=True) or not _flag(
        "DAS_MOONCAKE_DIVERGENT_HITS", default=False
    ):
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    init = Scheduler.__init__
    if getattr(init, "_das_divergent_hits", False):
        return

    @wraps(init)
    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _configure(self)

    setup._das_divergent_hits = True
    Scheduler.__init__ = setup
