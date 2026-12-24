# SPDX-License-Identifier: Apache-2.0
"""Producer or local repair of a one-step Qwen4 DMTP prefix.

The target and DFlash context are causal. Only Native MTP consumes the
successor. Its last QSA compression group must be regenerated on private
pages. No change to the token hashes exchanged with Mooncake.
"""

import logging
import os
from array import array
from collections import OrderedDict
from copy import copy
from functools import wraps
from hashlib import sha256
from types import SimpleNamespace

import torch

from .environment import qwen4_optional_ops_enabled

log = logging.getLogger(__name__)

# Scope extra checkpoint retention and HC snapshots to long requests. Keeping
# them for short conversations competes with the ordinary prefix working set.
_LOCAL_MIN_TOKENS = 64 * 1024
_MAX_SOURCES_PER_PREFIX = 4


def producer(config):
    from .qwen4_dmtp import _has_native_mtp_prefix

    kv = config.kv_transfer_config
    sp = config.speculative_config
    pc = config.parallel_config
    return (
        qwen4_optional_ops_enabled()
        and os.getenv("DAS_DMTP_BOUNDARY") == "1"
        and kv is not None
        and kv.kv_role == "kv_producer"
        and kv.kv_connector == "MooncakeConnector"
        and sp is not None
        and _has_native_mtp_prefix(sp)
        and config.cache_config.enable_prefix_caching
        and pc.pipeline_parallel_size == pc.tensor_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and getattr(config.model_config.hf_text_config, "mtp_num_hidden_layers", None)
        == 1
    )


def local_enabled():
    return (
        qwen4_optional_ops_enabled()
        and os.getenv("DAS_DMTP_LOCAL_BOUNDARY", "1") == "1"
    )


def _validated_local_profile(config):
    """Default only to the Qwen4 35B W8A8 / E5M2 profile tested on HCU."""
    text = config.model_config.hf_text_config
    schemes = getattr(getattr(config, "quant_config", None), "target_scheme_map", None)
    if not (
        getattr(config.cache_config, "cache_dtype", None) == "fp8_e5m2"
        and getattr(config.model_config, "quantization", None) == "compressed-tensors"
        and getattr(text, "num_hidden_layers", None) == 40
        and getattr(text, "hidden_size", None) == 2048
        and getattr(text, "hc_count", None) == 4
        and getattr(text, "num_experts", None) == 256
        and getattr(text, "num_experts_per_tok", None) == 8
        and isinstance(schemes, dict)
        and schemes
    ):
        return False
    return all(
        isinstance(scheme, dict)
        and getattr(scheme.get(part), "num_bits", None) == 8
        and getattr(scheme.get(part), "type", None) == "int"
        for scheme in schemes.values()
        for part in ("weights", "input_activations")
    )


def local(config):
    from .qwen4_dmtp import _has_native_mtp_prefix

    pc = config.parallel_config
    sp = config.speculative_config
    events = getattr(config, "kv_events_config", None)
    text = getattr(config.model_config, "hf_text_config", None)
    layers = getattr(text, "num_hidden_layers", None)
    return (
        local_enabled()
        and not (events and events.enable_kv_cache_events)
        and config.kv_transfer_config is None
        and sp is not None
        and _has_native_mtp_prefix(sp)
        and config.use_v2_model_runner
        and getattr(config.model_config, "max_model_len", _LOCAL_MIN_TOKENS + 1)
        > _LOCAL_MIN_TOKENS
        and config.cache_config.enable_prefix_caching
        and config.num_hash_lookahead_tokens == 1
        and pc.pipeline_parallel_size == pc.tensor_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and pc.data_parallel_size == 1
        and getattr(text, "mtp_num_hidden_layers", None) == 1
        and getattr(text, "indexer_compress_ratio", None) == 4
        # Decoder PLE IDs are one-based. The first MTP layer follows the backbone.
        and isinstance(layers, int)
        and layers + 1 not in (getattr(text, "ple_layer_ids", None) or ())
        and (
            os.getenv("DAS_DMTP_LOCAL_BOUNDARY") == "1"
            or _validated_local_profile(config)
        )
    )


def boundary_groups(config):
    def find(suffix):
        return [
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(
                "mtp.layers." in name and name.endswith(suffix)
                for name in group.layer_names
            )
        ]

    main = find(".self_attn.attn")
    index = find(".indexer.compressed_key_cache")
    if len(main) != 1 or len(index) != 1:
        raise ValueError(
            f"Unrecognized DMTP cache layout: {[g.layer_names for g in config.kv_cache_groups]}"
        )
    return main[0], index[0]


class _RepairBlocks(list):
    """Tag only a successful alternate lookup, not ordinary or partial hits."""


def private_tail(manager, *, selective=False):
    """Use Core's reserved CoW slots, retention and retirement protocol.

    Keep num_cached_block unchanged during admission. Never publish a pending
    copy or change the hash on the immutable source page.
    """
    count = manager.get_num_blocks_to_allocate
    admit = manager.add_local_computed_blocks

    def needs_copy(blocks):
        return bool(blocks) and (not selective or isinstance(blocks, _RepairBlocks))

    @wraps(count)
    def reserve(request_id, num_tokens, new_computed_blocks, *args, **kwargs):
        n = count(request_id, num_tokens, new_computed_blocks, *args, **kwargs)
        return n + int(needs_copy(new_computed_blocks))

    @wraps(admit)
    def redirect(
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        if needs_copy(new_computed_blocks) and (
            num_external_computed_tokens
            or new_computed_blocks[-1].is_null
            or len(new_computed_blocks) * manager.block_size
            != num_local_computed_tokens
        ):
            raise RuntimeError("DMTP repair requires a complete local prefix")
        admit(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        if needs_copy(new_computed_blocks):
            manager._partial_hit_reqs[request_id] = (
                len(new_computed_blocks) - 1,
                new_computed_blocks[-1],
            )

    manager.get_num_blocks_to_allocate = reserve
    manager.add_local_computed_blocks = redirect


def configure_cache(cache):
    coord = cache.coordinator
    groups = boundary_groups(coord.kv_cache_config)
    managers = [coord.single_type_managers[i] for i in sorted(set(groups))]
    if coord.scheduler_block_size % 4 or any(
        m.block_size != coord.scheduler_block_size for m in managers
    ):
        raise ValueError("Unsupported partial or heterogeneous DMTP page layout")
    # Keep the original manager for retention and block accounting. A
    # read-only lookup view can now match the extra page for text requests.
    lookup = copy(coord)
    lookup.attention_groups = [
        g._replace(use_eagle=False) for g in coord.attention_groups
    ]
    original = cache.get_computed_blocks
    for m in managers:
        private_tail(m)

    @wraps(original)
    def get(request, max_cache_hit_length=None):
        if (
            request.mm_features
            or request.prompt_embeds is not None
            or request.lora_request is not None
            or not cache.prefix_cache_lookup_enabled(request)
        ):
            return cache.empty_kv_cache_blocks, 0, 0
        limit = request.num_tokens - 1
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        blocks, hit, missing = lookup.find_longest_cache_hit(
            request.block_hashes, limit
        )
        if hit % coord.scheduler_block_size:
            return (
                cache.empty_kv_cache_blocks,
                0,
                hit - hit % coord.scheduler_block_size,
            )
        if (
            hit
            and cache.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", "incremental") == "full"
        ):
            coord.emit_cached_block_events(request, blocks)
        return (
            cache.create_kv_cache_blocks(blocks),
            hit,
            hit + missing if missing else 0,
        )

    cache.get_computed_blocks = get
    log.warning(
        "DMTP private boundary enabled groups=%s block=%d",
        groups,
        coord.scheduler_block_size,
    )


def _plain_prompt(req):
    return req.num_prompt_tokens >= _LOCAL_MIN_TOKENS and _plain_text(req)


def _plain_text(req, *, allow_preempted=False):
    return (
        not req.mm_features
        and req.prompt_embeds is None
        and req.lora_request is None
        and req.prompt_token_ids is not None
        and not req.resumable
        and not req.skip_reading_prefix_cache
        and (allow_preempted or not req.num_preemptions)
    )


def _refresh_waiting_hit(managers, request, normal):
    """Refresh a blocked native hit without pinning any pages."""
    blocks, hit, _ = normal
    if not _plain_text(request, allow_preempted=True):
        return
    # A preempted request already used its prefix. Its last committed
    # checkpoint may be evicted before a second lookup can observe it.
    if (
        not request.num_preemptions
        and getattr(request, "_das_waiting_hit", None) != hit
    ):
        request._das_waiting_hit = hit
        return
    # Core normally touches a hit at allocation. If a preceding prefill
    # keeps exhausting the batch, its next chunk can evict the unclaimed
    # state first. Only the terminal state matters for align-mode hits.
    # Leave attention and the existing order of shared prefixes alone.
    for manager in managers:
        group = blocks.blocks[manager.kv_cache_group_id]
        if not group:
            continue
        page = group[-1]
        if not page.is_null and page.ref_cnt == 0 and page.block_hash is not None:
            manager.block_pool.touch([page])
            manager.block_pool.free_blocks([page])


def _skip_discarded_slots(manager, get_request):
    """Suppress unpublishable writes confined to a single state page."""
    from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

    count = manager.get_num_blocks_to_allocate
    size = manager.block_size
    unit = manager.block_pool.hash_block_size

    def checkpoint(end):
        return get_mamba_prefill_checkpoint_position(
            end,
            unit,
            manager.drop_eagle_checkpoint_block,
            num_hash_lookahead_tokens=manager.block_pool.num_hash_lookahead_tokens,
        )

    @wraps(count)
    def reserve(
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        end = num_tokens_main_model
        if (
            end - total_computed_tokens > unit
            and (end - 1) // size == total_computed_tokens // size
        ):
            req = get_request(request_id)
            position = checkpoint(end)
            if (
                # Retention discards these slots equally for cold prefills,
                # ordinary hits and repaired forks sharing the same pool.
                req is not None
                and _plain_text(req)
                and end < req.num_prompt_tokens
                and position % size != 0
                and position != checkpoint(req.num_prompt_tokens)
                and position != req.shared_prefix_boundary
            ):
                # Sparse retention clears prefill_end. Restore it for this
                # chunk only. With start and end-1 in the same page the
                # legacy column is strictly before the input column, so
                # the worker rejects it without an explicit target.
                prefill_end = req.num_prompt_tokens
        return count(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            end,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )

    manager.get_num_blocks_to_allocate = reserve


def _align_checkpoint(manager):
    """Spend a discarded, interior GDN/PLE checkpoint on the previous page.

    The HCU checkpoint adapter already reserves a slot and transports explicit
    (physical block, start, end, position) targets to the worker. Change both
    the exported position and its cache key, never just the latter.
    """
    from .mamba_checkpoint_cache import is_mamba_prefill_checkpoint_valid

    original = manager.cache_blocks
    size = manager.block_size
    unit = manager.block_pool.hash_block_size

    @wraps(original)
    def cache_blocks(request, num_tokens, *args, **kwargs):
        rid = request.request_id
        chunk = manager._req_chunk_ranges.get(rid)
        if chunk and _plain_prompt(request):
            start, end = chunk
            pos = end - size
            if (
                start % size == end % size == 0
                and end == num_tokens < request.num_prompt_tokens - unit
                and request.shared_prefix_boundary != end - unit
                and is_mamba_prefill_checkpoint_valid(
                    start,
                    end,
                    pos,
                    unit,
                    size,
                    manager.kv_cache_spec.prefill_checkpoint_alignment,
                )
            ):
                target = manager._hcu_checkpoint_targets.get(rid)
                checkpoint = manager._checkpoints.get(rid)
                if target is not None and target[1:] == (start, end, end - unit):
                    manager._hcu_checkpoint_targets[rid] = (target[0], start, end, pos)
                elif target is None and checkpoint == (end - unit, pos // size - 1):
                    col = checkpoint[1]
                    block = manager.req_to_blocks[rid][col]
                    if not block.is_null and block.block_hash is None:
                        manager._checkpoints[rid] = (pos, col)
                        manager._hcu_checkpoint_targets[rid] = (block, start, end, pos)
        return original(request, num_tokens, *args, **kwargs)

    manager.cache_blocks = cache_blocks


def _local_layout(config, size, unit):
    if not unit or size <= unit or size % unit or unit % 4:
        return False
    try:
        groups = boundary_groups(config)
    except ValueError:
        return False
    return all(
        config.kv_cache_groups[g].kv_cache_spec.block_size == size for g in groups
    )


def local_for_cache(config, kv_config):
    """Use the same layout vetoes on the scheduler and the worker."""
    if not local(config):
        return False
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    # Worker groups can still be aggregated. Resolve the same per-layer
    # manager and block sizes as Core without changing the worker layout.
    if any(
        isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
        for g in kv_config.kv_cache_groups
    ):
        kv_config = generate_scheduler_kv_cache_config([kv_config])
    for group in kv_config.kv_cache_groups:
        cls = KVCacheSpecRegistry.get_manager_class(group.kv_cache_spec, group.role)
        if cls is None or cls.retains_longer_hit:
            return False
    if not _local_layout(kv_config, *resolve_kv_cache_block_sizes(kv_config, config)):
        return False
    main, index = boundary_groups(kv_config)
    # Combined groups expose a representative spec, not necessarily the
    # compressed cache. The model compression check above applies to both.
    ratio = kv_config.kv_cache_groups[index].kv_cache_spec.tokens_per_state
    return ratio == 4 or (main == index and ratio == 1)


def _release_discarded_checkpoints(manager, rid):
    # Independent slots never enter the decode table. A short intermediate
    # chunk can need a slot that sparse retention immediately declines to
    # hash. Retire those writes only after prefill output, not at allocation.
    slots = manager._hcu_checkpoint_blocks.get(rid)
    if not slots:
        return
    target = manager._hcu_checkpoint_targets.get(rid)
    discarded, keep = [], []
    for page in slots:
        if page.block_hash is not None or (target and page is target[0]):
            keep.append(page)
        else:
            discarded.append(page)
    if not discarded:
        return
    if keep:
        manager._hcu_checkpoint_blocks[rid] = keep
    else:
        del manager._hcu_checkpoint_blocks[rid]
    manager.block_pool.free_blocks(discarded)


def configure_local(
    cache,
    *,
    num_lookahead_tokens=0,
    has_scheduled_reqs=None,
    has_cold_prefill=None,
    async_budget=None,
    get_request=None,
):
    """Probe the *source* lookahead hash only at a proven text junction.

    The previous Core hash covers the salt and all preceding tokens. Verify
    the final hash unit separately, excluding only its successor. Never alter
    request hashes or install alternate keys in the block pool.
    """
    from vllm.v1.core.kv_cache_utils import get_block_hash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.request import RequestStatus

    coord = cache.coordinator
    size, unit = coord.scheduler_block_size, coord.hash_block_size
    if (
        cache.enable_kv_cache_events
        or cache.retained_hit_group_ids
        or not _local_layout(coord.kv_cache_config, size, unit)
    ):
        log.warning("DMTP local boundary unavailable for this cache layout")
        return
    main, index = boundary_groups(coord.kv_cache_config)
    # A separate causal full-attention group also needs a fork key to
    # cross the junction on replay. Copy, but do not recompute, that page.
    # Exclude specialized managers (e.g. circular buffers) and small state.
    managers = {
        g: manager
        for g, manager in enumerate(coord.single_type_managers)
        if g in (main, index)
        or (type(manager) is FullAttentionManager and manager.block_size == size)
    }
    for manager in managers.values():
        private_tail(manager, selective=True)

    checkpoint_managers = []
    if coord.retention_interval == size:
        for manager in coord.single_type_managers:
            if (
                hasattr(manager, "_hcu_checkpoint_targets")
                and manager.block_size == size
                and manager.cache_hit_alignment_tokens == unit
                and manager.has_prefill_checkpoint_blocks
            ):
                if get_request is not None:
                    _skip_discarded_slots(manager, get_request)
                _align_checkpoint(manager)
                checkpoint_managers.append(manager)
                log.warning(
                    "DMTP page-aligned checkpoint group=%d", manager.kv_cache_group_id
                )

    # Hints are not cache ownership. Bound their lifetime and retain no text.
    hints = OrderedDict()
    hint_count = 0
    # Duplicate hashes may resolve to any of several physical pages. Only
    # trust a page whose exact registration produced a worker snapshot.
    snapshots = {}
    capacity = coord.kv_cache_config.num_blocks
    original, free = cache.get_computed_blocks, cache.free

    def key(req, end):
        tail = array("I", req.prompt_token_ids[end - unit : end])
        return req.block_hashes[end // unit - 2], sha256(tail).digest()

    def finish_repair(request, col):
        # The first output proves that the prefill (and the private KV
        # rewrite) has run. Only now can a later exact replay cross the
        # junction. Use the fork's own lookahead hash, not a source alias.
        # Validate all groups before publishing any of them. A retained CoW
        # reference defers publication to the next output or normal finish.
        for manager in managers.values():
            pages = manager.req_to_blocks.get(request.request_id, ())
            if col >= len(pages) or not manager.block_pool.is_block_writable(
                pages[col]
            ):
                return False
        for group, manager in managers.items():
            pages = manager.req_to_blocks[request.request_id]
            manager.block_pool.cache_full_blocks(
                request=request,
                blocks=pages,
                num_cached_blocks=col,
                num_full_blocks=col + 1,
                block_size=size,
                kv_cache_group_id=group,
            )

        request._das_repaired_tail = False
        return True

    # With local speculation, Core calls this after non-stale model output,
    # after the prefill writes have completed. allocate_slots uses the coordinator
    # directly, so merely scheduling the final chunk cannot publish a page.
    cache_blocks = cache.cache_blocks

    @wraps(cache_blocks)
    def on_output(request, num_computed_tokens):
        result = cache_blocks(request, num_computed_tokens)
        if (
            getattr(request, "_das_repaired_tail", False)
            and request.status == RequestStatus.RUNNING
            and request.num_output_tokens
            and num_computed_tokens >= request.num_prompt_tokens
            and _plain_prompt(request)
            and finish_repair(request, request._das_local_hit // size - 1)
        ):
            for manager in checkpoint_managers:
                _release_discarded_checkpoints(manager, request.request_id)
        return result

    cache.cache_blocks = on_output

    @wraps(free)
    def publish(request):
        nonlocal hint_count
        # Only completed, newly prefilled pages have a worker HC snapshot.
        start = getattr(request, "_das_local_hit", None)
        # Core frees RUNNING requests *before* incrementing num_preemptions.
        if (
            start is not None
            and request.status
            in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_REPETITION,
            )
            and request.num_output_tokens
            and _plain_prompt(request)
        ):
            if getattr(request, "_das_repaired_tail", False):
                finish_repair(request, start // size - 1)
            pages = managers[main].req_to_blocks.get(request.request_id, ())
            stop = min(len(pages), (request.num_prompt_tokens - 1) // size)
            for col in range(start // size, stop):
                end = (col + 1) * size
                page = pages[col]
                tag = page.block_hash
                if (
                    tag is None
                    or get_block_hash(tag) != request.block_hashes[end // unit - 1]
                ):
                    continue
                k = key(request, end)
                snapshots[page.block_id] = tag
                # Distinct successor hashes may have different surviving GDN
                # checkpoints. A duplicate refreshes one slot, not the quota.
                sources = hints.setdefault(k, OrderedDict())
                hints.move_to_end(k)
                # Reinsert even an equal hash to retain the new tag object.
                if sources.pop(tag, None) is None:
                    hint_count += 1
                sources[tag] = page.block_id
                if len(sources) > _MAX_SOURCES_PER_PREFIX:
                    sources.popitem(last=False)
                    hint_count -= 1
                if hint_count > capacity:
                    oldest = next(iter(hints))
                    hints[oldest].popitem(last=False)
                    hint_count -= 1
                    if not hints[oldest]:
                        del hints[oldest]
        return free(request)

    def find_source(request, col, sources):
        end = col * size
        n = end // unit
        pool = managers[main].block_pool
        for tag, page_id in reversed(sources.items()):
            source_hash = get_block_hash(tag)
            if source_hash == request.block_hashes[n - 1]:
                continue
            probe = request.block_hashes[: n - 1] + [source_hash]
            blocks, hit, _ = coord.find_longest_cache_hit(probe, end)
            if hit != end or any(
                len(blocks[g]) != col or blocks[g][-1].is_null for g in managers
            ):
                continue
            page = blocks[main][-1]
            # Core returns the first duplicate. If it has no HC snapshot,
            # use the hinted duplicate only while its registration is live.
            if (
                page.block_hash != tag
                or snapshots.get(page.block_id) is not page.block_hash
            ):
                page = pool.blocks[page_id]
                if (
                    page.block_hash is not tag
                    or not pool.cached_block_hash_to_block.contain(tag, page_id)
                ):
                    continue
            selected = tuple(
                _RepairBlocks(group) if i in managers else group
                for i, group in enumerate(blocks)
            )
            selected[main][-1] = page
            return selected
        return None

    @wraps(original)
    def get(request, max_cache_hit_length=None):
        normal = original(request, max_cache_hit_length)
        if (
            has_cold_prefill is not None
            and checkpoint_managers
            and normal[1] >= _LOCAL_MIN_TOKENS
            and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and has_cold_prefill()
        ):
            _refresh_waiting_hit(checkpoint_managers, request, normal)
        if not _plain_prompt(request) or not cache.prefix_cache_lookup_enabled(request):
            if hasattr(request, "_das_local_hit"):
                del request._das_local_hit
                request._das_repaired_tail = False
            return normal
        request._das_local_hit = normal[1]
        request._das_repaired_tail = False
        limit = request.num_prompt_tokens - 1
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        for col in range(limit // size, normal[1] // size, -1):
            end = col * size
            sources = hints.get(key(request, end))
            if not sources or (
                len(sources) == 1
                and get_block_hash(next(iter(sources)))
                == request.block_hashes[end // unit - 1]
            ):
                continue
            selected = find_source(request, col, sources)
            if selected is None:
                return normal
            # A longer hit can need MORE free slots than native admission:
            # the private tail and its source coexist until CoW completes.
            # Probe with Core's admission cap (no per-step checkpoint plan),
            # including the draft slots that can cross a page on the last
            # chunk. Fall back before the scheduler picks the chunk size.
            full = min(request.num_tokens, cache.max_model_len)
            required = coord.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(full + num_lookahead_tokens, cache.max_model_len),
                new_computed_blocks=selected,
                num_encoder_tokens=0,
                total_computed_tokens=end,
                num_local_computed_tokens=end,
                num_tokens_main_model=full,
                apply_admission_cap=True,
                prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            )
            # Match KVCacheManager.allocate_slots: the first admission is
            # exempt, even with a nonzero watermark. Scheduler.running may
            # be replaced or grow between admissions in the same step.
            running = has_scheduled_reqs is not None and has_scheduled_reqs()
            if (
                cache.watermark_blocks
                and running
                and request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            ):
                required += cache.watermark_blocks
            # The full-input cap counts only one state + checkpoint. The next
            # async chunk can start before the first chunk's state is retired.
            # Account for the overlapping pair per aligned state group, but
            # never hold back the first request or change native admission.
            if running and async_budget:
                limit, prior_pages = async_budget(
                    selected[main][-1], len(checkpoint_managers), full, full - end
                )
                # An earlier chunk or decode can evict the last request even if
                # that victim itself skips the next scheduling opportunity.
                required += prior_pages
                if full - end > limit:
                    required += 2 * len(checkpoint_managers)
            if required > cache.block_pool.get_num_free_blocks():
                return normal
            request._das_local_hit = end
            request._das_repaired_tail = True
            return cache.create_kv_cache_blocks(selected), end, 0
        return normal

    cache.get_computed_blocks = get
    cache.free = publish
    log.warning(
        "DMTP local boundary enabled groups=%s block=%d unit=%d min_prompt=%d",
        tuple(managers),
        size,
        unit,
        _LOCAL_MIN_TOKENS,
    )


def _next_step_pages(scheduler, req, start, drafts):
    """Read-only marginal cost on the already allocated tables."""
    if start < req.num_tokens:
        # Before _update_after_schedule the tables already reflect this
        # chunk, but Core reads the checkpoint start from the old request
        # cursor. Project only the cursor on a shallow copy for admission.
        if req.num_computed_tokens != start:
            req = copy(req)
            req.num_computed_tokens = start
        return max(0, scheduler._request_remaining_blocks(req))
    return _chunk_pages(scheduler, req, start, 1 + drafts)


def _chunk_pages(scheduler, req, start, tokens):
    """Project one allocation without changing the worker's checkpoint plan."""
    cache = scheduler.kv_cache_manager
    end = min(start + tokens, cache.max_model_len - 1)
    if end <= start:
        return 0
    return max(
        0,
        cache.coordinator.get_num_blocks_to_allocate(
            request_id=req.request_id,
            num_tokens=min(end + scheduler.num_lookahead_tokens, cache.max_model_len),
            new_computed_blocks=cache.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=start,
            num_local_computed_tokens=start,
            num_tokens_main_model=end,
            apply_admission_cap=True,
        ),
    )


def _fence_first_decode(scheduler, output):
    """Budget earlier chunks and decodes before allowing a fork to decode."""
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    for req in scheduler.running:
        rid = req.request_id
        if rid not in output.num_scheduled_tokens:
            continue
        if (
            not req.is_prefill_chunk
            and req.num_computed_tokens + 2 - req.num_output_placeholders
            >= req.num_prompt_tokens + req.max_tokens
        ):
            continue
        # AsyncScheduler has installed the actual draft placeholders. State
        # groups ignore attention's lookahead when computing their page count.
        needed = _next_step_pages(
            scheduler, req, req.num_computed_tokens, len(req.spec_token_ids)
        )
        if (
            needed > free
            and not req.is_prefill_chunk
            and getattr(req, "_das_repaired_tail", False)
            and req.num_computed_tokens == req.num_prompt_tokens
            and not req.num_preemptions
        ):
            req.next_decode_eligible_step = max(
                req.next_decode_eligible_step, scheduler.current_step + 2
            )
        else:
            free -= needed


def _mark_local_repairs(scheduler, *, async_mode=False):
    # Keep the repair obligation independent of the CoW plan: a missing
    # plan must not turn an alternate hit into an ordinary replay.
    original = scheduler._update_after_schedule

    @wraps(original)
    def update(scheduler_output):
        new_repair = False
        for data in scheduler_output.scheduled_new_reqs:
            req = scheduler.requests[data.req_id]
            # Cold misses (hit == 0) are sources too. A streaming input may
            # resume inside the final four rows after unsaved decode steps.
            if hasattr(req, "_das_local_hit") and _plain_prompt(req):
                data._das_hc_source = True
            if getattr(req, "_das_repaired_tail", False) and not req.num_preemptions:
                data._das_repair_end = req._das_local_hit
                new_repair = True
        # Core drops completed chunks from this set during update. Check
        # before it runs and avoid scanning pure decode batches.
        check_decode = async_mode and (
            new_repair
            or (
                bool(scheduler._inflight_prefills)
                and any(
                    getattr(r, "_das_repaired_tail", False)
                    for r in scheduler._inflight_prefills
                )
            )
        )
        result = original(scheduler_output)
        if check_decode:
            _fence_first_decode(scheduler, scheduler_output)
        return result

    scheduler._update_after_schedule = update


def _track_prefill_budget(scheduler):
    """Mirror Core's remaining query and input budgets at local lookup."""
    cache = scheduler.kv_cache_manager
    config = scheduler.scheduler_config
    start = cache.new_step_starts
    reserve = scheduler._reserve_prefill_lookahead
    used = count = demand = overlap = 0
    next_chunk = None
    # Account only when a fork is actually probed. Allocation of each
    # preceding request has completed by then, and each is counted once.
    prior = []

    @wraps(start)
    def reset():
        nonlocal used, count, demand, overlap, next_chunk
        used = count = demand = overlap = 0
        next_chunk = None
        prior.clear()
        return start()

    @wraps(reserve)
    def account(request, num_computed_tokens, num_new_tokens):
        nonlocal used, count
        # Final chunk size for both running and waiting requests, including
        # replay tokens (allocate_slots sees only tokens past the hit).
        # Failed allocation stops admission; a preemption skips the waiting
        # loop entirely. Neither requires a refund before the next reset.
        tokens = reserve(request, num_computed_tokens, num_new_tokens)
        if tokens:
            used += tokens
            count += 1
            end = num_computed_tokens + tokens
            if end < request.num_tokens or request.max_tokens > 1:
                prior.append((request, end))
        return tokens

    def remaining(source, checkpoint_groups, full, suffix):
        nonlocal demand, overlap, next_chunk
        slots = scheduler.vllm_config.speculative_config.max_num_new_slots_for_drafting
        # A request at the head of the next batch gets a fresh budget.
        # Don't apply the candidate fork's *current* residual limit to it.
        chunk_limit = min(
            scheduler.max_num_scheduled_tokens, config.max_num_batched_tokens - slots
        )
        batch_limit = min(
            scheduler.max_num_scheduled_tokens,
            config.max_num_batched_tokens - (count + 1) * slots,
        )
        limit = batch_limit - used
        # A configured threshold is a safe lower bound even if Core raises
        # it adaptively. A replay window consumes query budget as well.
        if config.long_prefill_token_threshold > 0:
            limit = min(limit, config.long_prefill_token_threshold)
            chunk_limit = min(chunk_limit, config.long_prefill_token_threshold)
        limit -= scheduler.prefix_replay_tokens
        for req, end in prior:
            demand += _next_step_pages(scheduler, req, end, scheduler.num_spec_tokens)
            # Core counts remaining attention pages, but caps aligned
            # state at a single allocation. A second prefill can need
            # another state and checkpoint before the first is retired.
            # Charge this overlap only at admission, not again when
            # fencing the immediately following decode.
            if req.num_tokens - end > chunk_limit:
                overlap += 2 * checkpoint_groups
                if count == 1:
                    next_chunk = (req, end)
        prior.clear()
        required = demand + overlap
        if next_chunk is not None and count == 1 and suffix <= limit:
            # If the fork can decode alongside the next chunk, its first
            # output publishes the private page before a second chunk can
            # evict it. Reserve the decode state instead of both writes
            # only when no new attention page or checkpoint is needed.
            size = cache.coordinator.scheduler_block_size
            decode = 1 + scheduler.num_spec_tokens
            lookahead = scheduler.num_lookahead_tokens

            def crosses_page(end):
                return (end - 1) // size != (end + decode - 1) // size

            if (
                not scheduler.adaptive_long_prefill_threshold
                and chunk_limit + decode <= batch_limit
                and decode <= cache.coordinator.hash_block_size
                and not crosses_page(full + lookahead)
            ):
                # State pages do not include attention's lookahead. A
                # partial last page can absorb the entire first decode.
                decode_pages = checkpoint_groups if crosses_page(full) else 0
                # Only the next chunk competes with the first decode.
                # Later attention pages in the full-input forecast
                # need not coexist with that decode's state.
                req, end = next_chunk
                immediate = _chunk_pages(scheduler, req, end, chunk_limit)
                required = max(demand, immediate + decode_pages)
        # With local (non-deferred) CoW, Core drops the source hold at
        # the end of schedule(). Credit only a previously free main source
        # against *next step* demand, never against this step's allocation.
        if demand and not scheduler.defer_block_free and source.ref_cnt == 0:
            required -= 1
        return limit, required

    cache.new_step_starts = reset
    scheduler._reserve_prefill_lookahead = account
    return remaining


def _configure_local_scheduler(scheduler):
    def has_cold_prefill():
        # Short and cold prefills compete for the idle state pages. Do not
        # reorder the source checkpoints of a burst of related forks.
        return any(
            req.num_prompt_tokens < _LOCAL_MIN_TOKENS
            or getattr(req, "_das_local_hit", None) == 0
            for req in scheduler._inflight_prefills
        )

    configure_local(
        scheduler.kv_cache_manager,
        num_lookahead_tokens=scheduler.num_lookahead_tokens,
        has_scheduled_reqs=lambda: bool(scheduler.running),
        has_cold_prefill=has_cold_prefill
        if scheduler.scheduler_config.async_scheduling
        else None,
        get_request=scheduler.requests.get,
        async_budget=(
            _track_prefill_budget(scheduler)
            if scheduler.scheduler_config.async_scheduling
            else None
        ),
    )
    _mark_local_repairs(
        scheduler, async_mode=scheduler.scheduler_config.async_scheduling
    )


def install():
    from vllm.v1.core.sched.scheduler import Scheduler

    init = Scheduler.__init__
    if getattr(init, "_das_boundary", False):
        return

    @wraps(init)
    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if producer(self.vllm_config):
            if self.connector.supports_divergent_local_hybrid_hits:
                raise ValueError("DMTP repair requires a common hit boundary")
            configure_cache(self.kv_cache_manager)
        elif local_for_cache(self.vllm_config, self.kv_cache_manager.kv_cache_config):
            _configure_local_scheduler(self)

    setup._das_boundary = True
    Scheduler.__init__ = setup


def project(model, hidden, ids):
    """Exactly the TP1 pre-attention part of Qwen4ExpMultiTokenPredictor."""
    (layer,) = model.layers
    x = model.fc_embedding(model.pre_fc_norm_embedding(model.embed_input_ids(ids)))
    h = model.pre_fc_norm_hidden(hidden).view(len(ids), -1, x.size(-1))
    h = (x[:, None] + model.fc_hidden(h)).flatten(1)
    return layer.attn_hyper_connection.mix(h)[1]


def write_group(model, hidden, ids, end, main_page, index_page, page_size):
    """Rebuild the final four keys together, including the compressed index."""
    attn = model.layers[0].self_attn
    index = attn.indexer
    x = project(model, hidden, ids)
    device = x.device
    pos = torch.arange(end - 4, end, device=device)
    axes = pos.expand(3, -1).contiguous()
    rows = torch.arange(4, device=device)
    main_slots = (main_page + 1) * page_size - 4 + rows
    compressed_slots = torch.full_like(rows, -1)
    compressed_slots[-1] = (index_page + 1) * (page_size // 4) - 1
    # A complete group reads no previous ring keys. The next chunk starts
    # aligned and has no dependency on this group's scratch slots.
    raw = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=pos,
        slot_mapping=torch.full_like(rows, -1),
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        token_to_req=torch.zeros(4, dtype=torch.int32, device=device),
    )
    compressed = SimpleNamespace(
        slot_mapping=compressed_slots,
        k_work_metadata=torch.zeros((1, 2), dtype=torch.int32, device=device),
    )
    qkv, _ = attn.qkv_proj(x)
    if attn.use_fused_qsa_prepare:
        q, keys = index.project(x)
        gate = x.new_empty((4, attn.num_heads, attn.head_dim))
        index._fused_prepare(
            q, keys, axes, raw, compressed, attn, qkv, main_slots, gate
        )
    else:
        _, raw_keys = index.project_qk(x, axes)
        index._update_and_compress(raw_keys, axes, raw, compressed)
        _, k, v, _ = attn._project_qkv_gate(qkv, axes)
        attn.impl.do_kv_cache_update(
            attn,
            k.view(4, attn.num_kv_heads, -1),
            v.view(4, attn.num_kv_heads, -1),
            attn.kv_cache,
            main_slots,
        )


class Boundary:
    """One retained compression group per physical MTP page, TP1 text only."""

    def __init__(self, config, helper, *, selective=False):
        self.selective = selective
        self.main, self.index = boundary_groups(config)
        self.size = config.kv_cache_groups[self.main].kv_cache_spec.block_size
        self.model = helper.model.model
        (layer,) = self.model.layers
        if layer.ple is not None or layer.self_attn.indexer.compress_ratio != 4:
            raise ValueError("Unsupported MTP boundary layer")
        self.sources = set()
        self.pages = {}
        self.copies = {}
        self.pending = {}
        self.count = 0
        if selective:
            log.info("DMTP local worker ready groups=%s", (self.main, self.index))

    def update(self, output):
        if self.pending:
            raise RuntimeError("Previous DMTP boundary repair was not consumed")
        if self.selective:
            # MRV2 admits resumed requests as new, possibly reusing an ID
            # retired in this very output. Keep the decision across chunks.
            self.sources.difference_update(getattr(output, "finished_req_ids", ()))
            self.sources.difference_update(
                getattr(output, "preempted_req_ids", None) or ()
            )
            if not output.scheduled_new_reqs:
                return
        self.copies = {dst: src for src, dst in output.kv_cache_block_copies or ()}
        for req in output.scheduled_new_reqs:
            end = req.num_computed_tokens
            if self.selective:
                if getattr(req, "_das_hc_source", False):
                    self.sources.add(req.req_id)
                else:
                    self.sources.discard(req.req_id)
                expected = getattr(req, "_das_repair_end", None)
                if expected is None:
                    continue
                if end != expected or not end:
                    raise RuntimeError("Inconsistent scheduled DMTP repair boundary")
            elif not end:
                continue
            if (
                end % self.size
                or not req.prompt_token_ids
                or end >= len(req.prompt_token_ids)
            ):
                raise RuntimeError("Unexpected DMTP prefix boundary")
            i = end // self.size - 1
            main, index = (req.block_ids[g][i] for g in (self.main, self.index))
            if main not in self.copies or index not in self.copies:
                raise RuntimeError("Refusing to repair a shared MTP cache page")
            self.pending[req.req_id] = (
                end,
                main,
                index,
                req.prompt_token_ids[end - 3 : end + 1],
            )

    def step(self, batch, metadata, hidden):
        if not batch.has_prefill:
            return
        attn = self.model.layers[0].self_attn
        table = metadata[attn.layer_name].block_table
        saves = []
        for i, rid in enumerate(batch.req_ids[: batch.num_reqs]):
            if not batch.is_prefilling_np[i]:
                continue
            save = not self.selective or rid in self.sources
            if not save and rid not in self.pending:
                continue
            start = int(batch.num_computed_tokens_np[i])
            if rid in self.pending:
                end, main, index, ids = self.pending.pop(rid)
                src = self.copies[main]
                snapshot = self.pages.get(src)
                if snapshot is None or snapshot[0] != start or start != end:
                    raise RuntimeError("Missing MTP boundary checkpoint")
                write_group(
                    self.model,
                    snapshot[1],
                    torch.tensor(ids, device=hidden.device, dtype=torch.long),
                    end,
                    main,
                    index,
                    self.size,
                )
                self.count += 1
                if self.count & (self.count - 1) == 0:
                    log.warning(
                        "DMTP repaired private boundary=%d count=%d", end, self.count
                    )
            if not save:
                continue
            stop = min(
                start + int(batch.num_scheduled_tokens[i]), int(batch.prefill_len_np[i])
            )
            offset = int(batch.query_start_loc_np[i])
            for col in range(start // self.size, (stop - 1) // self.size + 1):
                end = (col + 1) * self.size
                lo, hi = max(start, end - 4), min(stop, end)
                if hi > lo:
                    saves.append((i, col, end, lo, hi, offset + lo - start))
        if self.pending:
            raise RuntimeError("Missing scheduled DMTP boundary repair")
        if not saves:
            return
        # One batched D2H for page ownership, never one sync per token.
        reqs, cols = zip(*[(s[0], s[1]) for s in saves])
        page_ids = table[list(reqs), list(cols)].tolist()
        for page, (_, _, end, lo, hi, row) in zip(page_ids, saves):
            if page <= 0:
                raise RuntimeError("Cannot publish null DMTP page")
            if lo == end - 4:
                self.pages[page] = (end, hidden.new_empty((4, hidden.size(-1))))
            boundary, state = self.pages[page]
            if boundary != end:
                raise RuntimeError("MTP checkpoint owner changed inside a chunk")
            state[lo - end + 4 : hi - end + 4].copy_(hidden[row : row + hi - lo])
