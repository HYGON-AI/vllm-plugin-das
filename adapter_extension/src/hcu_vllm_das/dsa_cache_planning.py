# SPDX-License-Identifier: Apache-2.0
"""Plan independent PCP pools before Core converts byte budgets to blocks."""
import sys
from dataclasses import replace
from functools import wraps

from vllm.logger import init_logger
from vllm.v1.core import kv_cache_planning as planning

from .dsa_cache_pools import (
    IndependentDSACacheBuilder, _active_sequence_limit, _is_compressor_pool, _pool_demands,
    _sizing,
)

logger = init_logger(f'vllm.{__name__}')
_native_plan = planning.plan_kv_cache


def _fits_one(sizing, budget, override):
    if override is not None:
        return sizing.units <= override
    return sizing.layout(1).total_bytes <= budget


def _max_context(config, groups, sizing, budget, override):
    model = config.model_config
    original = model.max_model_len
    low, high = 0, original
    try:
        while low < high:
            mid = (low + high + 1) // 2
            model.max_model_len = mid
            candidate = replace(sizing, demands=_pool_demands(config, groups))
            if _fits_one(candidate, budget, override):
                low = mid
            else:
                high = mid - 1
        return low
    finally:
        model.max_model_len = original


def _grow_compressor_slots(config, groups, sizing, bundles, budget):
    # Keep the largest affordable full-context bundle count fixed.
    layout = sizing.layout(bundles)
    active_limit = _active_sequence_limit(config)
    current = min((pages - 1 for group, pages in zip(groups, layout.counts, strict=True)
                   if _is_compressor_pool(group)), default=active_limit)
    low, high = current, active_limit
    while low < high:
        middle = (low + high + 1) // 2
        expanded = sizing.with_compressor_slot_floor(groups, middle).layout(bundles)
        if expanded.total_bytes <= budget:
            low = middle
        else:
            high = middle - 1
    if low == current:
        return None
    expanded = sizing.with_compressor_slot_floor(groups, low).layout(bundles)
    logger.info(
        'Independent DSA KV pool plan: %d full-context bundles, %d compressor '
        'slots, %d extra bytes for compressor state within a %d-byte budget',
        bundles, low, expanded.total_bytes - layout.total_bytes, budget,
    )
    return low


def _grow_swa_headroom(sizing, bundles, budget, batch_tokens):
    # Keep the bundle count and compressor slots fixed. Price the same
    # token prefix in every SWA pool, including wire storage and alignment.
    base = sizing.layout(bundles)
    full = replace(sizing, swa_headroom_tokens=batch_tokens).layout(bundles)
    if full.counts == base.counts:
        return 0
    if full.total_bytes <= budget:
        return batch_tokens
    low, high = 0, batch_tokens - 1
    while low < high:
        mid = (low + high + 1) // 2
        trial = replace(sizing, swa_headroom_tokens=mid).layout(bundles)
        if trial.total_bytes <= budget:
            low = mid
        else:
            high = mid - 1
    return low


@wraps(_native_plan)
def _plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_builder

    builder = get_kv_cache_config_builder(vllm_config)
    if not global_kv_cache_groups or not isinstance(builder, IndependentDSACacheBuilder):
        return _native_plan(vllm_config, layer_configs, available_memory, global_kv_cache_groups)

    # Layer Split requires PP=1. Every PCP rank has all groups, including
    # receive slots for remote layers. Geometry uses the worst owner pitch.
    names = {name for group in global_kv_cache_groups for name in group.layer_names}
    if len(layer_configs) != len(available_memory) or any(spec.keys() != names for spec in layer_configs):
        raise ValueError('Independent PCP cache workers must agree on their layer set')
    budget = min(available_memory)
    override = vllm_config.cache_config.num_gpu_blocks_override
    groups = global_kv_cache_groups
    model = vllm_config.model_config
    sizing = _sizing(vllm_config, groups)
    if not _fits_one(sizing, budget, override):
        if model.original_max_model_len == -1:
            length = _max_context(vllm_config, groups, sizing, budget, override)
            if not length:
                raise ValueError('Cannot auto-fit max_model_len: independent KV pools cannot hold one token')
            logger.info('Auto-fit independent KV pools: reducing max_model_len from %d to %d',
                        model.max_model_len, length)
            model.max_model_len = length
            sizing = replace(sizing, demands=_pool_demands(vllm_config, groups))
        elif override is not None:
            raise ValueError(f'Independent KV pools need at least {sizing.units} logical blocks, got {override}')
        else:
            # Independent pools have nonlinear floors and a wire region.
            # The native scalar bytes-per-block hint cannot price this layout.
            fit = _max_context(vllm_config, groups, sizing, budget, None)
            raise ValueError(
                f"To serve at least one request of length {model.max_model_len}, "
                f"independent KV pools need {sizing.layout(1).total_bytes} bytes, "
                f"but only {budget} are available (estimated maximum length {fit})."
            )

    blocks = sizing.blocks_for_budget(budget) if override is None else override
    compressor_slot_floor = None
    swa_headroom_tokens = 0
    if override is None:
        bundles = blocks // sizing.units
        compressor_slot_floor = _grow_compressor_slots(
            vllm_config, groups, sizing, bundles, budget)
        if sizing.async_swa:
            if compressor_slot_floor is not None:
                sizing = sizing.with_compressor_slot_floor(groups, compressor_slot_floor)
            swa_headroom_tokens = _grow_swa_headroom(
                sizing, bundles, budget, vllm_config.scheduler_config.max_num_batched_tokens)
    plans = []
    for _ in layer_configs:
        plan = builder.get_kv_cache_config_from_groups(
            vllm_config, groups, blocks, compressor_slot_floor=compressor_slot_floor,
            swa_headroom_tokens=swa_headroom_tokens)
        plan.kv_tp_replicas = planning.kv_cache_groups_tp_replicas(
            groups, vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.parallel_config.decode_context_parallel_size,
        )
        plan.kv_cache_layout = vllm_config.cache_config.kv_cache_layout
        plan.global_kv_cache_groups = tuple(groups)
        plan.pipeline_stages = (planning.KVCacheStage(
            bytes_per_block=builder._get_pool_bytes_per_block(vllm_config, groups),
            layers=frozenset(names)),)
        plans.append(plan)
    if getattr(vllm_config.scheduler_config, 'async_scheduling', False):
        shared = any(peak is not None for _, peak in sizing.async_swa)
        base = sizing.counts(blocks // sizing.units)
        extra = {i: plans[0].pool_blocks[i] - base[i]
                 for i, (_, peak) in enumerate(sizing.async_swa) if peak is not None}
        logger.info(
            'Independent DSA async SWA layout=%s, full-context bundles=%d, '
            'extra SWA pages=%d, extra pages by pool=%s',
            'shared' if shared else 'native', blocks // sizing.units, sum(extra.values()), extra,
        )
    # Scheduler owns admission metadata only. Workers own the backing tensors.
    return plans[0].for_scheduler(), plans


def install_budget_planner():
    # EngineCore imports the entry point by value. The platform selects the
    # builder during get_global_kv_cache_groups, before the first budget plan.
    engine = sys.modules.get('vllm.v1.engine.core')
    for module in (planning, engine):
        if module is not None and getattr(module, 'plan_kv_cache', None) is _native_plan:
            module.plan_kv_cache = _plan
