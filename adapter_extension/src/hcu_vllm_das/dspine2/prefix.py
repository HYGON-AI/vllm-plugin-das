# SPDX-License-Identifier: Apache-2.0
"""Discover sub-page text forks for Qwen4 DSpine2 Mooncake producers."""

from collections import OrderedDict
from functools import wraps
import logging
import os

from . import is_dspine2

logger = logging.getLogger(f"vllm.{__name__}")


def _text(request):
    return (
        not request.mm_features
        and request.prompt_embeds is None
        and request.lora_request is None
    )


class _PageIndex:
    """Remember fine hashes, never physical blocks or token IDs.

    One recent chain per page-start hash is enough to learn a fork. A stale
    hint can only miss: re-resolve the owner's terminal hash in Core's pool
    before attaching an interior alias. Core owns alias eviction and CoW.
    """

    def __init__(self, dense):
        self.dense = dense
        self.pool = dense.block_pool
        self.unit = self.pool.hash_block_size
        self.width = dense.block_size // self.unit
        self.pages = OrderedDict()
        # Bound retained hash objects independently of context length and QPS.
        self.capacity = max(1, 65536 // self.width)

    def remember(self, request, first, end):
        hashes = request.block_hashes
        for start in range(first, end, self.width):
            stop = min(start + self.width, end)
            if stop - start < 2:
                continue
            key = hashes[start]
            self.pages[key] = tuple(hashes[start:stop])
            self.pages.move_to_end(key)
            if len(self.pages) > self.capacity:
                self.pages.popitem(last=False)

    def extend(self, request, known, limit):
        hashes = request.block_hashes
        start = known // self.dense.block_size * self.width
        upper = min(len(hashes), limit // self.unit)
        if start >= upper:
            return False
        chain = self.pages.get(hashes[start])
        if not chain:
            return False
        stop = min(upper - start, len(chain))
        count = 1
        while count < stop and chain[count] == hashes[start + count]:
            count += 1
        pos = (start + count) * self.unit
        if pos <= known or count == len(chain):
            return False
        group = self.dense.kv_cache_group_id
        blocks = self.pool.get_cached_block(chain[-1], [group])
        if (
            not blocks
            or blocks[0].block_hash_num_tokens != (start + len(chain)) * self.unit
        ):
            return False
        self.pool.cache_partial_block(
            request=request,
            block=blocks[0],
            num_tokens=pos,
            kv_cache_group_id=group,
            block_size=self.dense.block_size,
        )
        return True


def _configure(scheduler):
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )

    cfg = scheduler.vllm_config
    kv = cfg.kv_transfer_config
    if (
        kv is None
        or kv.kv_role != "kv_producer"
        or kv.kv_connector != "MooncakeConnector"
        or not is_dspine2(cfg.speculative_config)
        or cfg.speculative_config.method != "dflash"
        or not cfg.cache_config.enable_mamba_shared_prefix_checkpoint
        or not cfg.cache_config.enable_prefix_caching
        or not scheduler.mamba_partial_cache_hit
        or scheduler.use_eagle_block_drop
        or scheduler.num_hash_lookahead_tokens
        or scheduler.mamba_shared_prefix_checkpoint
    ):
        return

    cache = scheduler.kv_cache_manager
    coord = cache.coordinator
    managers = coord.single_type_managers
    active = [m for m in managers if m.kv_cache_spec.prefix_cacheable]
    dense_groups = [m for m in active if type(m) is FullAttentionManager]
    recurrent = [m for m in active if isinstance(m, MambaManager)]
    if (
        len(dense_groups) != 1
        or not recurrent
        or len(active) != 1 + len(recurrent)
        or coord.num_reprefillable_tokens
        or coord.eagle_group_ids
        or any(m.block_size != coord.scheduler_block_size for m in active)
        or coord.scheduler_block_size % scheduler.hash_block_size
        or cache.enable_kv_cache_events
    ):
        logger.warning(
            "DSpine2 prefix: keeping native lookup for layout %s",
            [(type(m).__name__, m.block_size) for m in active],
        )
        return

    dense = dense_groups[0]
    index = _PageIndex(dense)
    publish = dense.cache_blocks
    lookup = cache.get_computed_blocks

    @wraps(publish)
    def remember(request, num_tokens, *args, **kwargs):
        first = dense.num_cached_block.get(request.request_id, 0)
        publish(request, num_tokens, *args, **kwargs)
        if not _text(request):
            return
        # Only index positions published by FullAttentionManager: complete
        # pages and the final prompt tail (one logit token held back).
        end = (
            min(num_tokens, request.num_prompt_tokens) // dense.block_size * index.width
        )
        tail = (request.num_prompt_tokens - 1) // index.unit
        if num_tokens >= tail * index.unit:
            end = max(end, tail)
        index.remember(
            request, first * index.width, min(end, len(request.block_hashes))
        )

    @wraps(lookup)
    def get(request, max_cache_hit_length=None):
        result = lookup(request, max_cache_hit_length)
        if not cache.prefix_cache_lookup_enabled(request) or not _text(request):
            return result
        _, hit, junction = result
        limit = request.num_prompt_tokens - 1
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        if index.extend(request, junction or hit, limit):
            # Reconcile every group again. Never claim an attention-only hit
            # as computed: missing GDN/PLE state must first be materialized.
            return lookup(request, max_cache_hit_length)
        return result

    reset = cache.reset_prefix_cache

    @wraps(reset)
    def clear():
        if not reset():
            return False
        index.pages.clear()
        return True

    cache.reset_prefix_cache = clear
    dense.cache_blocks = remember
    cache.get_computed_blocks = get
    # DFlash has no next-token dependency. Arm the existing junction path
    # without changing Eagle drop semantics or the hash format.
    scheduler.mamba_shared_prefix_checkpoint = True
    cache.mamba_shared_prefix_checkpoint = True
    for manager in recurrent:
        manager.shared_prefix_checkpoint = True
        if manager.has_prefill_checkpoint_blocks and coord.retention_interval != 0:
            from .checkpoint import protect_junction

            protect_junction(manager, scheduler.requests)
    if (
        scheduler.mamba_has_prefill_checkpoint_blocks
        and os.getenv("DAS_DSPINE2_WHOLE_SUFFIX") == "1"
    ):
        from .checkpoint import prefer_whole_suffix

        prefer_whole_suffix(scheduler)
    logger.info(
        "DSpine2 shared prefix enabled (page=%d, unit=%d, recurrent=%d)",
        dense.block_size,
        index.unit,
        len(recurrent),
    )


def install():
    from vllm.v1.core.sched.scheduler import Scheduler

    init = Scheduler.__init__
    if getattr(init, "_das_dspine2_prefix", False):
        return

    @wraps(init)
    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _configure(self)
        cfg = self.vllm_config
        kv = cfg.kv_transfer_config
        if (
            kv is not None
            and kv.kv_role == "kv_producer"
            and kv.kv_connector == "MooncakeConnector"
            and is_dspine2(cfg.speculative_config)
        ):
            from . import prefill_trace

            prefill_trace.configure(self)

    setup._das_dspine2_prefix = True
    Scheduler.__init__ = setup
