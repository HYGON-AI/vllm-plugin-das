# SPDX-License-Identifier: Apache-2.0
"""Separately sized, owner-local KV pools in one native backing allocation.

``num_blocks`` is an admission accounting unit, not a tensor's page count.
Each pool has its own native block IDs and an explicitly sized byte interval.
Each bundle accounts for one maximum-length request. Async PCP producers
share the second batch's sliding-window allowance across requests. The
compressor state pool can hold more requests because its per-request demand
does not grow with the context length.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import lcm
from typing import NamedTuple

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _get_layer_block_stride
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec, KVCacheConfig, KVCacheTensor, MLAAttentionSpec,
    SlidingWindowMLASpec, UniformTypeKVCacheSpecs, compute_layout_strides,
)

from .dsa_cache_layout import _owner, _specs
from .dsa_cache_layer_split import split_config, transport_payload_offset
from .dsa_prefill_pages import is_layer_split_mooncake_producer

WIRE_BYTES_PER_UNIT = 256
BACKING_ALIGNMENT = 4096  # native ROCm allocator/RDMA registration granularity
MIN_COMPRESSOR_SLOTS = 32


@dataclass
class IndependentKVCacheConfig(KVCacheConfig):
    pool_blocks: tuple[int, ...] = ()
    pool_pitches: tuple[int, ...] = ()
    pool_demands: tuple[int, ...] = ()
    pool_offsets: tuple[int, ...] = ()
    wire_offset: int = 0
    wire_bytes: int = 0
    layer_pool: dict[str, int] = field(default_factory=dict)
    compressor_slot_floor: int | None = None
    swa_headroom_tokens: int = 0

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


def _is_compressor_pool(group):
    return all(isinstance(spec, CircularBufferSpec) for _, spec in _specs(group))


def _active_sequence_limit(config):
    scheduler = config.scheduler_config
    return getattr(scheduler, 'max_num_active_seqs', None) or scheduler.max_num_seqs


def _pool_minimums(config, groups):
    scheduler = config.scheduler_config
    peers = config.parallel_config.prefill_context_parallel_size
    w4a8_pcp8 = (peers == 8
                 and getattr(config.model_config, 'quantization', None) == 'hcu_dsv41_ct_w4a8')
    speculation = getattr(config, 'speculative_config', None)
    lookahead = (config.num_lookahead_tokens
                 if w4a8_pcp8 and getattr(speculation, 'method', None) == 'dspark' else 0)
    active_limit = _active_sequence_limit(config)
    compressor_slots = active_limit if w4a8_pcp8 else min(MIN_COMPRESSOR_SLOTS, active_limit)
    minimums = []
    for group in groups:
        spec = next(iter(_specs(group)))[1]
        if _is_compressor_pool(group):
            # W4A8 PCP8 can fill the scheduler with short requests even when
            # the byte budget fits only a few maximum-context bundles.
            minimum = compressor_slots
        elif lookahead and isinstance(spec, SlidingWindowMLASpec):
            # The native SWA demand covers a single full-budget query. A batch
            # of complete PCP prefills reserves lookahead and rounds each
            # request to pages independently, in both target and draft pools.
            tokens = scheduler.max_num_batched_tokens
            shortest = 2 * peers * spec.sliding_window
            requests = min(scheduler.max_num_seqs, tokens // shortest)
            minimum = cdiv(tokens + requests * (lookahead + spec.block_size - 1),
                           spec.block_size)
        else:
            minimum = 0
        minimums.append(minimum)
    return tuple(minimums)


class _PoolLayout(NamedTuple):
    counts: tuple[int, ...]
    wire_offset: int
    wire_bytes: int
    total_bytes: int


class _SwaPeak(NamedTuple):
    in_flight_pages: int
    block_size: int
    tail_pages: int
    compressor_pool: int | None
    fallback_slots: int

    def reservation(self, bundles, minimums, demand):
        # Each request holds one exclusive ring until free, including
        # finished requests awaiting Mooncake handoff. Exclude the null
        # page and account for any later increase in the compressor floor.
        slots = self.fallback_slots
        if self.compressor_pool is not None:
            slots = max(bundles, minimums[self.compressor_pool])
        pinned = self.in_flight_pages + slots * self.tail_pages
        # Admit a full prompt before the mixed final batch retires.
        return max(pinned, demand) + demand


@dataclass(frozen=True)
class _PoolSizing:
    costs: tuple[int, ...]
    demands: tuple[int, ...]
    minimums: tuple[int, ...]
    # One-step pages per bundle and the aggregate in-flight floor, per pool.
    async_swa: tuple[tuple[int, _SwaPeak | None], ...] = ()
    swa_headroom_tokens: int = 0

    @property
    def units(self):
        return sum(self.demands)

    def _reservations(self, bundles):
        if not self.async_swa:
            return tuple(bundles * demand for demand in self.demands)
        pages = []
        for demand, (single, peak) in zip(self.demands, self.async_swa, strict=True):
            native = bundles * demand
            if peak is not None:
                floor = peak.reservation(bundles, self.minimums, demand)
                # Short jobs admitted ahead of the next long prompt can
                # consume part of the current batch before its full-fit check.
                floor += cdiv(self.swa_headroom_tokens, peak.block_size)
                native = min(native, max(bundles * single, floor))
            pages.append(native)
        return tuple(pages)

    def counts(self, bundles):
        return tuple(max(pages, floor) + 1 for pages, floor in zip(
            self._reservations(bundles), self.minimums, strict=True))

    def with_compressor_slot_floor(self, groups, slots):
        return replace(self, minimums=tuple(
            max(floor, slots) if _is_compressor_pool(group) else floor
            for group, floor in zip(groups, self.minimums, strict=True)
        ))

    def layout(self, bundles):
        counts = self.counts(bundles)
        wire_offset = sum(n * cost for n, cost in zip(counts, self.costs))
        # Keep the normal transfer chunk even for a small admission budget.
        # Floor and null pages have physical IDs and also need header slots.
        payload_start = transport_payload_offset(wire_offset, max(counts))
        wire_bytes = max(WIRE_BYTES_PER_UNIT * sum(self._reservations(bundles)),
                         payload_start - wire_offset + WIRE_BYTES_PER_UNIT)
        total = cdiv(wire_offset + wire_bytes, BACKING_ALIGNMENT) * BACKING_ALIGNMENT
        return _PoolLayout(counts, wire_offset, wire_bytes, total)

    def blocks_for_budget(self, budget):
        # Without floors, null pages and alignment this is a lower bound on
        # the price of each additional maximum-length request.
        growth = tuple(s for s, _ in self.async_swa) if self.async_swa else self.demands
        slope = sum((cost + WIRE_BYTES_PER_UNIT) * d
                    for cost, d in zip(self.costs, growth, strict=True))
        low, high = 0, budget // slope
        while low < high:
            mid = (low + high + 1) // 2
            if self.layout(mid).total_bytes <= budget:
                low = mid
            else:
                high = mid - 1
        return low * self.units


def _shared_swa_pages(config, groups, demands):
    """Bound a producer's shared window without reducing Core admission caps.

    The reader may still need both scheduled batches. Their combined token
    count is bounded globally. Allow retained history, draft lookahead and
    a page of alignment slack for every sequence in addition to both batches.
    The next admission can overlap that entire footprint. _reservations
    caps the shared floor at the original per-bundle two-step reservations.
    """
    shared_pages = (config.additional_config or {}).get('hcu_async_swa_shared_pages', True)
    if not isinstance(shared_pages, bool):
        raise ValueError('hcu_async_swa_shared_pages requires a JSON boolean')
    if not shared_pages:
        return ()
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    if (not getattr(scheduler, 'async_scheduling', False)
            or not getattr(config, 'use_v2_model_runner', False)
            or not is_layer_split_mooncake_producer(config)
            or parallel.prefill_context_parallel_size != 8
            or parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.tensor_parallel_size != 1 or parallel.decode_context_parallel_size != 1
            or getattr(config.model_config, 'quantization', None) != 'hcu_dsv41_ct_w4a8'
            or getattr(getattr(config, 'speculative_config', None), 'method', None) != 'dspark'
            or not scheduler.enable_chunked_prefill
            or config.max_in_flight_tokens != 2 * scheduler.max_num_batched_tokens
            or config.cache_config.num_gpu_blocks_override is not None
            or config.model_config.original_max_model_len == -1):
        return ()
    budget = scheduler.max_num_batched_tokens
    compressor = next((i for i, group in enumerate(groups)
                       if demands[i] == 1 and _is_compressor_pool(group)), None)
    shared = []
    for group, demand in zip(groups, demands, strict=True):
        spec = next(iter(_specs(group)))[1]
        # DCP width is one above. The spec may still advertise sharding,
        # which does not partition the window on a single DCP rank.
        if (isinstance(spec, SlidingWindowMLASpec)
                and budget % spec.block_size == 0
                and all(s == spec for _, s in _specs(group))):
            single = spec.max_admission_blocks_per_request(
                budget, config.model_config.max_model_len)
            tail = cdiv(spec.num_retained_tokens + config.num_lookahead_tokens,
                        spec.block_size) + 1
            peak = _SwaPeak(config.max_in_flight_tokens // spec.block_size, spec.block_size, tail,
                            compressor, scheduler.max_num_seqs)
            shared.append((min(demand, single), peak))
        else:
            shared.append((demand, None))
    return tuple(shared)


def _sizing(config, groups):
    _, _, costs, demands = pool_geometry(config, groups)
    return _PoolSizing(costs, demands, _pool_minimums(config, groups),
                       _shared_swa_pages(config, groups, demands))


def unit_cost(config, groups):
    # Scalar quotation for callers of Core's bytes-per-block interface.
    # The initial byte-budget plan uses the actual nonlinear layout below.
    sizing = _sizing(config, groups)
    return cdiv(sizing.layout(1).total_bytes, sizing.units)


def materialize(config, groups, num_blocks, rank, *, compressor_slot_floor=None,
                swa_headroom_tokens=0):
    offsets, pitches, costs, demands = pool_geometry(config, groups)
    sizing = _PoolSizing(costs, demands, _pool_minimums(config, groups),
                         _shared_swa_pages(config, groups, demands), swa_headroom_tokens)
    if compressor_slot_floor is not None:
        sizing = sizing.with_compressor_slot_floor(groups, compressor_slot_floor)
    bundles = num_blocks // sizing.units
    if bundles < 1:
        raise ValueError('Independent DSA pools cannot hold one maximum-length request')
    num_blocks = bundles * sizing.units
    counts, wire_offset, wire_bytes, total = sizing.layout(bundles)
    starts, cursor = [], 0
    for count, cost in zip(counts, costs):
        starts.append(cursor)
        cursor += count * cost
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
        layer_pool=layer_pool, compressor_slot_floor=compressor_slot_floor,
        swa_headroom_tokens=swa_headroom_tokens)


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

    def get_kv_cache_config_from_groups(
        self, vllm_config, kv_cache_groups, num_blocks, *, compressor_slot_floor=None,
        swa_headroom_tokens=0,
    ):
        return materialize(vllm_config, kv_cache_groups, num_blocks, rank=0,
                           compressor_slot_floor=compressor_slot_floor,
                           swa_headroom_tokens=swa_headroom_tokens)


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
    local = materialize(config, cache_config.kv_cache_groups, cache_config.num_blocks, rank,
                        compressor_slot_floor=cache_config.compressor_slot_floor,
                        swa_headroom_tokens=cache_config.swa_headroom_tokens)
    if (local.pool_blocks, local.pool_offsets) != (cache_config.pool_blocks, cache_config.pool_offsets):
        raise ValueError('Worker independent-pool geometry differs from engine plan')
    register_transport_regions({n: (local.wire_offset, local.wire_bytes,
        local.pool_blocks[p]) for n, p in local.layer_pool.items()})
    return replace(cache_config, kv_cache_tensors=local.kv_cache_tensors)
