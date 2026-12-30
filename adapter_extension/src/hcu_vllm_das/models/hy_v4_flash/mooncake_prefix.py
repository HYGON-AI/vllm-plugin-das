# SPDX-License-Identifier: Apache-2.0
"""Reuse dense KV on a Mooncake decode worker receiving a fresh SWA window."""

from copy import copy

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

logger = init_logger(__name__)


def remote_prefix_hit(scheduler, request, max_cache_hit_length):
    """Return a local hit only when the entire SWA window comes from P.

    A previous transfer stored the old prompt's *final* window on D. That
    window need not cover the shared prefix. Native Mooncake always supplies
    the new final window, so only full-attention groups (including IndexPool)
    have to agree on the start of a sufficiently long remote suffix.
    """
    params = request.kv_transfer_params
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    if (
        not params
        or not params.get("do_remote_prefill")
        or not all(params.get(key) for key in (
            "remote_bootstrap_addr", "remote_engine_id", "transfer_id"
        ))
        or not request.prompt_token_ids
        or request.num_tokens != len(request.prompt_token_ids)
        or request.resumable
        or not manager.prefix_cache_lookup_enabled(request)
        or not isinstance(coordinator, HybridKVCacheCoordinator)
        or scheduler.aux_output_connector is not None
        or scheduler.recompute_kv_load_failures
        or scheduler.prefix_replay_tokens
        or manager.enable_kv_cache_events
    ):
        return None

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnector,
    )

    connector = scheduler.connector
    if type(connector) is not MooncakeConnector:
        return None
    if not connector.connector_scheduler.is_kv_consumer:
        return None

    loaded = set(connector.get_loaded_kv_cache_group_ids(request))
    full_groups = []
    window = 0
    for group in coordinator.attention_groups:
        if not loaded.issuperset(group.group_ids):
            return None
        if isinstance(group.spec, SlidingWindowSpec):
            if group.spec.extra_retained_tokens:
                return None
            # Core allocates for the next position N, then rewinds to N-1
            # after ACK. Do not bypass local reconciliation if the rewind
            # needs a page outside the range allocated for the transfer.
            swa = coordinator.single_type_managers[group.group_ids[0]]
            first_needed = max(0, request.num_tokens - group.spec.sliding_window)
            skipped = swa.get_num_skipped_tokens(request.num_tokens)
            if skipped // swa.block_size > first_needed // swa.block_size:
                return None
            window = max(window, group.spec.sliding_window)
        elif isinstance(group.spec, FullAttentionSpec):
            full_groups.append(group)
        else:
            return None
    if not window or not full_groups:
        return None

    # Keep Core's hash, alignment and speculative tail-drop rules. The lookup
    # view shares the live pools but never changes the real coordinator. Empty
    # SWA entries cause Core to allocate the final window as remote blocks.
    lookup = copy(coordinator)
    lookup.attention_groups = full_groups
    limit = request.num_tokens - 1
    if max_cache_hit_length is not None:
        limit = min(limit, max_cache_hit_length)
    blocks, hit, uncached = lookup.find_longest_cache_hit(request.block_hashes, limit)
    if not hit or hit % scheduler.block_size or request.num_tokens - hit < window:
        return None
    logger.info_once("HY4 Flash Mooncake reuses local KV with remote SWA window")
    boundary = hit + uncached if uncached else 0
    return manager.create_kv_cache_blocks(blocks), hit, boundary, False
