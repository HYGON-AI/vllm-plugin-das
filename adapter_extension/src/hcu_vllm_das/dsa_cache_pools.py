# SPDX-License-Identifier: Apache-2.0
"""Separately sized, owner-local KV pools in one native backing allocation.

``num_blocks`` is an admission accounting unit, not a tensor's page count.
Each pool has its own native block IDs and an explicitly sized byte interval.
One reservation bundle holds one maximum-length request in every pool. The
compressor state pool can hold more requests because its per-request demand
does not grow with the context length.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from functools import wraps
from math import lcm

from vllm.logger import init_logger
from vllm.v1.core import kv_cache_planning as core_planning
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _get_layer_block_stride
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec, KVCacheConfig, KVCacheTensor, MLAAttentionSpec,
    SlidingWindowMLASpec, UniformTypeKVCacheSpecs, compute_layout_strides,
)

from .dsa_cache_layout import _owner, _specs
from .dsa_cache_layer_split import split_config

WIRE_BYTES_PER_UNIT = 256
BACKING_ALIGNMENT = 4096  # native ROCm allocator/RDMA registration granularity
MIN_COMPRESSOR_SLOTS = 32
logger = init_logger(__name__)


@dataclass
class IndependentKVCacheConfig(KVCacheConfig):
    pool_blocks: tuple[int, ...] = ()
    pool_pitches: tuple[int, ...] = ()
    pool_demands: tuple[int, ...] = ()
    pool_offsets: tuple[int, ...] = ()
    wire_offset: int = 0
    wire_bytes: int = 0
    layer_pool: dict[str, int] = field(default_factory=dict)

    @property
    def needs_kv_cache_zeroing(self):
        # Core zeroes mixed precision because a shared block can change dtype
        # when it moves between groups. Here IDs never move between pools.
        # Every persistent layer keeps its own fixed offset and storage dtype;
        # remote scratch is overwritten by a complete page before each read.
        # Main/indexer quantization tags differ, but their persistent regions
        # never exchange bytes. There is no Mamba read-before-write state.
        # Do not invoke Core's global-ID zeroer on pool-local IDs.
        for group in self.kv_cache_groups:
            precisions = {s.dtype for _, s in _specs(group)}
            if len(precisions) != 1:
                raise ValueError('Independent KV pool contains mixed precisions')
        if self.has_mamba_layers:
            raise ValueError('Independent DSA pools do not support Mamba zeroing')
        return False

    def num_blocks_of(self, tensor):
        if tensor.host_resident:
            raise ValueError('Independent DSA pools cannot contain host tensors')
        return self.pool_blocks[self.layer_pool[tensor.layers[0]]]


def merge_swa_groups(groups):
    """Merge only identical SWA semantics; never group solely by byte size."""
    result = []
    for group in groups:
        specs = dict(_specs(group))
        first = next(iter(specs.values()))
        if not isinstance(first, SlidingWindowMLASpec) or any(s != first for s in specs.values()):
            result.append(group)
            continue
        for i, previous in enumerate(result):
            previous_specs = dict(_specs(previous))
            if (all(s == first for s in previous_specs.values())
                    and (group.is_eagle_group, group.host_resident, group.enable_kv_transfer, group.role)
                    == (previous.is_eagle_group, previous.host_resident, previous.enable_kv_transfer, previous.role)):
                combined = previous_specs | specs
                result[i] = replace(previous, layer_names=list(combined),
                    kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(combined))
                break
        else:
            result.append(group)
    return result


def indexer_receive_slot(prefix: str) -> bool:
    return prefix.endswith('.indexer.k_cache')


def pool_geometry(config, groups):
    selected = split_config(config)
    if selected is None:
        raise ValueError('Independent DSA pools require Layer Split')
    if getattr(getattr(config, 'kernel_config', None), 'enable_jit_warmup', False):
        raise ValueError('Independent DSA pools require the resolved eager policy: JIT warmup disabled')
    width, ids = selected
    all_specs = [(name, spec) for g in groups for name, spec in _specs(g)]
    if any(g.host_resident for g in groups) or not all_specs:
        raise ValueError('Independent DSA pools require nonempty device-only groups')
    if any(not isinstance(s, (MLAAttentionSpec, SlidingWindowMLASpec, CircularBufferSpec))
           or not s.has_layer_views for _, s in all_specs):
        raise ValueError('Unsupported cache spec for independent DSA pools')
    alignment = lcm(8, *(s.dtype.itemsize for _, s in all_specs),
                    *(s.get_block_stride_alignment() for _, s in all_specs))
    pitches = {n: _get_layer_block_stride(s) for n, s in all_specs}
    offsets = [{} for _ in range(width)]
    costs = []
    for group in groups:
        if len({s.dtype for _, s in _specs(group)}) != 1:
            raise ValueError('Independent KV pool contains mixed precisions')
        cost = 0
        for rank in range(width):
            cursor = 0
            remote_main, remote_indexer = [], []
            for name, spec in _specs(group):
                owner = _owner(name, ids, width, is_draft=spec.is_draft)
                if owner is not None and owner != rank:
                    (remote_indexer if indexer_receive_slot(name) else remote_main).append(name)
                else:
                    offsets[rank][name] = cursor
                    cursor += pitches[name]
            for receive_slot in (remote_main, remote_indexer):
                for name in receive_slot:
                    offsets[rank][name] = cursor
                cursor += max((pitches[name] for name in receive_slot), default=0)
            cost = max(cost, cursor)
        costs.append((cost + alignment - 1) // alignment * alignment)
    return offsets, pitches, tuple(costs), _pool_demands(config, groups)


def _pool_demands(config, groups):
    demands = tuple(
        (spec.max_memory_usage_bytes(config) + spec.page_size_bytes - 1) // spec.page_size_bytes
        for spec in (group.kv_cache_spec for group in groups)
    )
    if min(demands) <= 0:
        raise ValueError('Invalid cache admission demand')
    return demands


def _pool_page_floors(config, groups):
    scheduler = config.scheduler_config
    active_limit = getattr(scheduler, 'max_num_active_seqs', None) or scheduler.max_num_seqs
    compressor_slots = min(MIN_COMPRESSOR_SLOTS, active_limit)
    return tuple(
        compressor_slots if all(isinstance(spec, CircularBufferSpec) for _, spec in _specs(group)) else 0
        for group in groups
    )


@dataclass(frozen=True)
class _PoolBudget:
    costs: tuple[int, ...]
    demands: tuple[int, ...]
    floors: tuple[int, ...]

    @property
    def units(self):
        return sum(self.demands)

    def page_counts(self, bundles):
        return tuple(max(bundles * demand, floor) + 1
                     for demand, floor in zip(self.demands, self.floors))

    def size(self, bundles):
        size = sum(count * cost for count, cost in zip(self.page_counts(bundles), self.costs))
        size += WIRE_BYTES_PER_UNIT * bundles * self.units
        return (size + BACKING_ALIGNMENT - 1) // BACKING_ALIGNMENT * BACKING_ALIGNMENT

    def max_bundles(self, available_bytes):
        marginal = sum(cost * demand for cost, demand in zip(self.costs, self.demands))
        marginal += WIRE_BYTES_PER_UNIT * self.units
        low, high = 0, max(0, available_bytes // marginal)
        while low < high:
            middle = (low + high + 1) // 2
            if self.size(middle) <= available_bytes:
                low = middle
            else:
                high = middle - 1
        return low


def _pool_budget(config, groups):
    _, _, costs, demands = pool_geometry(config, groups)
    return _PoolBudget(costs, demands, _pool_page_floors(config, groups))


def unit_cost(config, groups):
    # Compatibility for Core callers that require one block price. Admission
    # uses the exact byte budget, including the one-time pages and alignment.
    pool = _pool_budget(config, groups)
    return (pool.size(1) + pool.units - 1) // pool.units


def materialize(config, groups, num_blocks, rank):
    offsets, pitches, costs, demands = pool_geometry(config, groups)
    pool_budget = _PoolBudget(costs, demands, _pool_page_floors(config, groups))
    bundles = num_blocks // pool_budget.units
    if bundles < 1:
        raise ValueError('Independent DSA pools cannot hold one maximum-length request')
    num_blocks = bundles * pool_budget.units
    counts = pool_budget.page_counts(bundles)
    starts, cursor = [], 0
    for count, cost in zip(counts, costs):
        starts.append(cursor)
        cursor += count * cost
    wire_offset = cursor
    wire_bytes = WIRE_BYTES_PER_UNIT * num_blocks
    total = pool_budget.size(bundles)
    tensors, layer_pool = [], {}
    layout = config.cache_config.get_resolved_kv_cache_layout()
    for pool, group in enumerate(groups):
        for name, spec in _specs(group):
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec, counts[pool], 1, layout,
                fixed_strides=(pitches[name], costs[pool], None, None, None))
            tensors.append(KVCacheTensor(size=total, layers=[name],
                layer_stride=layer_stride, block_stride=block_stride,
                offset=starts[pool] + offsets[rank][name]))
            layer_pool[name] = pool
    return IndependentKVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=tensors,
        kv_cache_groups=groups, prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        pool_blocks=counts, pool_pitches=costs, pool_demands=demands,
        pool_offsets=tuple(starts), wire_offset=wire_offset, wire_bytes=wire_bytes,
        layer_pool=layer_pool)


def _fit_model_len(config, groups, pool, budget, override=None):
    def fits(candidate):
        return candidate.size(1) <= budget if override is None else candidate.units <= override

    model = config.model_config
    original = model.max_model_len
    if fits(pool):
        return original

    low, high = 0, original - 1
    try:
        while low < high:
            model.max_model_len = (low + high + 1) // 2
            candidate = replace(pool, demands=_pool_demands(config, groups))
            if fits(candidate):
                low = model.max_model_len
            else:
                high = model.max_model_len - 1
        return low
    finally:
        model.max_model_len = original


def _plan_independent_pools(config, specs, available_memory, groups):
    # PCP changes ownership and strides, while every worker has the same
    # logical groups. Use the limiting worker's bytes for the shared capacity.
    layer_names = {name for group in groups for name in group.layer_names}
    if any(spec.keys() != layer_names for spec in specs):
        raise ValueError('Independent DSA pools require the same KV groups on each PCP rank')
    budget = min(available_memory)
    override = config.cache_config.num_gpu_blocks_override
    model = config.model_config
    pool = _pool_budget(config, groups)
    if model.original_max_model_len == -1:
        fitted = _fit_model_len(config, groups, pool, budget, override)
        if not fitted:
            raise ValueError('Cannot auto-fit max_model_len: insufficient independent DSA KV cache capacity')
        if fitted < model.max_model_len:
            logger.info('Auto-fit max_model_len: reduced from %d to %d for independent DSA pools',
                        model.max_model_len, fitted)
            model.max_model_len = fitted
            pool = replace(pool, demands=_pool_demands(config, groups))

    if override is None:
        core_planning._check_enough_kv_cache_memory(
            budget, lambda: pool.size(1), model.max_model_len,
            lambda bytes_: _fit_model_len(config, groups, pool, bytes_),
        )
        bundles = pool.max_bundles(budget)
    else:
        bundles = override // pool.units
        logger.info('Using an explicit block override of %d for independent DSA pools', override)

    plans = [materialize(config, groups, bundles * pool.units, rank=0) for _ in specs]
    parallel = config.parallel_config
    for plan in plans:
        plan.kv_tp_replicas = core_planning.kv_cache_groups_tp_replicas(
            plan.kv_cache_groups, parallel.tensor_parallel_size, parallel.decode_context_parallel_size)
    return plans


def install_exact_pool_planner():
    # The v0.33 builder API takes a block count derived from a linear price.
    # Independent pools have a fixed reserve and a per-bundle cost, so route
    # their byte budgets before Core converts them to a block count.
    original = core_planning.get_kv_cache_configs
    if getattr(original, '_hcu_exact_dsa_pools', False):
        return
    engine = sys.modules.get('vllm.v1.engine.core')
    if getattr(engine, 'get_kv_cache_configs', original) is not original:
        raise RuntimeError('Independent DSA KV planner found a different Core planner alias')

    @wraps(original)
    def plan(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups):
        if global_kv_cache_groups and split_config(vllm_config) is not None:
            from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
            if isinstance(get_kv_cache_config_builder(vllm_config), IndependentDSACacheBuilder):
                return _plan_independent_pools(
                    vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups)
        return original(vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups)

    plan._hcu_exact_dsa_pools = True
    core_planning.get_kv_cache_configs = plan
    if engine is not None and hasattr(engine, 'get_kv_cache_configs'):
        engine.get_kv_cache_configs = plan


def separate_draft_groups(groups, draft_names, *, mark_eagle=False):
    """Keep draft block tables independent even when native specs compare equal."""
    separated = []
    for group in groups:
        for is_draft in (False, True):
            specs = {name: replace(spec, is_draft=is_draft)
                     for name, spec in _specs(group) if (name in draft_names) == is_draft}
            if not specs:
                continue
            spec = (UniformTypeKVCacheSpecs.from_specs(specs)
                    if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
                    else next(iter(specs.values())))
            separated.append(replace(group, layer_names=list(specs), kv_cache_spec=spec,
                                     is_eagle_group=is_draft and mark_eagle))
    return separated


class DSparkConsumerCacheBuilder(DefaultKVCacheConfigBuilder):
    def get_kv_cache_groups(self, vllm_config, kv_cache_spec):
        draft_names = {name for name, spec in kv_cache_spec.items() if spec.is_draft}
        groups = super().get_kv_cache_groups(vllm_config, kv_cache_spec)
        return separate_draft_groups(groups, draft_names)


class IndependentDSACacheBuilder(DefaultKVCacheConfigBuilder):
    def get_kv_cache_groups(self, vllm_config, kv_cache_spec):
        draft_names = {name for name, spec in kv_cache_spec.items() if spec.is_draft}
        groups = super().get_kv_cache_groups(vllm_config, kv_cache_spec)
        if split_config(vllm_config) is None:
            return groups
        if draft_names:
            groups = separate_draft_groups(groups, draft_names, mark_eagle=True)
        return merge_swa_groups(groups)

    def _get_pool_bytes_per_block(self, vllm_config, kv_cache_groups):
        return unit_cost(vllm_config, kv_cache_groups)

    def get_kv_cache_config_from_groups(self, vllm_config, kv_cache_groups, num_blocks):
        return materialize(vllm_config, kv_cache_groups, num_blocks, rank=0)


def select_scheduler(config):
    scheduler = config.scheduler_config
    name = ('IndependentAsyncScheduler' if getattr(scheduler, 'async_scheduling', False)
            else 'IndependentScheduler')
    selected = 'hcu_vllm_das.dsa_cache_scheduler.' + name
    current = getattr(scheduler, 'scheduler_cls', None)
    if current not in (None, selected):
        raise ValueError('Independent DSA pools cannot replace a foreign scheduler')
    scheduler.scheduler_cls = selected


def localize(config, cache_config, rank):
    from .dsa_cache_layer_split import register_transport_regions
    local = materialize(config, cache_config.kv_cache_groups, cache_config.num_blocks, rank)
    if (local.pool_blocks, local.pool_offsets) != (cache_config.pool_blocks, cache_config.pool_offsets):
        raise ValueError('Worker independent-pool geometry differs from engine plan')
    register_transport_regions({n: (local.wire_offset, local.wire_bytes,
        local.pool_blocks[p]) for n, p in local.layer_pool.items()})
    return replace(cache_config, kv_cache_tensors=local.kv_cache_tensors)
