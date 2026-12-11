# SPDX-License-Identifier: Apache-2.0
"""Native request lifetimes with an independently bounded pool per KV group."""
import time
from sys import float_info

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator, KVCacheCoordinatorNoPrefixCache,
)
from vllm.v1.core.sched.scheduler import PauseState, Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.request import RequestStatus

from .dsa_cache_pools import IndependentKVCacheConfig
from .dsa_prefill_pages import (
    PrefillRequest, is_layer_split_mooncake_producer, keeps_prompt_rows,
)


class PoolCollection:
    """Only the aggregate operations consumed by the native KVCacheManager.

    IDs are pool-local. Deferred frees carry their originating pool. The Core
    error API supplies unqualified IDs, so invalidation conservatively evicts
    that ID in every pool, without freeing or modifying any live page.
    """
    def __init__(self, pools, pitches):
        self.pools = tuple(pools)
        self.pitches = tuple(pitches)
        self.num_gpu_blocks = sum(p.num_gpu_blocks for p in pools)

    def get_num_free_blocks(self):
        return sum(p.get_num_free_blocks() for p in self.pools)

    def get_usage(self):
        total = sum((p.num_gpu_blocks - 1) * size
                    for p, size in zip(self.pools, self.pitches))
        free = sum(p.get_num_free_blocks() * size
                   for p, size in zip(self.pools, self.pitches))
        return 1 - free / total if total else 0.0

    def free_blocks(self, blocks):
        by_pool = {}
        for block in blocks:
            if block.pool not in self.pools:
                raise ValueError('Cannot free a block from a foreign KV pool')
            by_pool.setdefault(block.pool, []).append(block)
        for pool, selected in by_pool.items():
            pool.free_blocks(selected)

    def evict_blocks(self, block_ids):
        for pool in self.pools:
            pool.evict_blocks({i for i in block_ids if 0 <= i < pool.num_gpu_blocks})

    def take_events(self):
        return [event for pool in self.pools for event in pool.take_events()]


class IndependentAdmission:
    def get_num_blocks_to_allocate(
        self, request_id, num_tokens, new_computed_blocks, num_encoder_tokens,
        total_computed_tokens, num_local_computed_tokens, num_tokens_main_model,
        apply_admission_cap=False, prefill_end=0,
    ):
        # All supported DSA groups use the native attention/state signatures.
        # Preflight every pool before Core can mutate any request allocation.
        # The extra SWA pages let complete cold prefills use the whole token
        # budget. Cached/partial prefills keep the original admission ceiling.
        complete_cold_prefill = (
            total_computed_tokens == 0 and 0 < prefill_end == num_tokens_main_model
        )
        if self.retention_interval != 0:
            prefill_end = 0
        total = 0
        for i, manager in enumerate(self.single_type_managers):
            need = manager.get_num_blocks_to_allocate(
                request_id, num_tokens, new_computed_blocks[i],
                total_computed_tokens, num_local_computed_tokens,
                num_tokens_main_model, apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end)
            free = manager.block_pool.get_num_free_blocks()
            if not complete_cold_prefill:
                free = max(0, free - self.cold_prefill_swa_pages[i])
            if need > free:
                return self.block_pool.get_num_free_blocks() + 1
            total += need
        return total


class IndependentNoPrefix(IndependentAdmission, KVCacheCoordinatorNoPrefixCache):
    pass


class IndependentHybrid(IndependentAdmission, HybridKVCacheCoordinator):
    pass


def install_independent_pools(manager, config):
    if not isinstance(config, IndependentKVCacheConfig):
        raise TypeError('Independent scheduler requires an independent KV plan')
    previous = manager.coordinator
    classes = {KVCacheCoordinatorNoPrefixCache: IndependentNoPrefix,
               HybridKVCacheCoordinator: IndependentHybrid}
    if type(previous) not in classes:
        raise ValueError('Unsupported independent-pool coordinator')
    if len(previous.single_type_managers) != len(config.pool_blocks):
        raise ValueError('Independent pool/group count mismatch')
    if any(m.req_to_blocks for m in previous.single_type_managers):
        raise ValueError('Cannot replace KV pools after request admission')
    old = previous.block_pool
    pools = [BlockPool(n, old.enable_caching, old.hash_block_size,
                       old.enable_kv_cache_events, old.metrics_collector,
                       old.num_hash_lookahead_tokens, old.medium)
             for n in config.pool_blocks]
    coordinator = object.__new__(classes[type(previous)])
    coordinator.__dict__.update(previous.__dict__)
    for single, pool in zip(coordinator.single_type_managers, pools):
        single.block_pool = pool
        single._null_block = pool.null_block
    coordinator.block_pool = PoolCollection(pools, config.pool_pitches)
    bundles = config.num_blocks // sum(config.pool_demands)
    coordinator.cold_prefill_swa_pages = tuple(
        max(0, count - bundles * demand - 1)
        if isinstance(single, SlidingWindowManager) else 0
        for single, count, demand in zip(
            coordinator.single_type_managers, config.pool_blocks, config.pool_demands, strict=True,
        )
    )
    if isinstance(coordinator, HybridKVCacheCoordinator):
        coordinator.verify_and_split_kv_cache_groups()
    manager.coordinator = coordinator
    manager.block_pool = coordinator.block_pool


def _prefill_batch_wait_ms(config):
    wait_ms = (config.additional_config or {}).get("hcu_prefill_batch_wait_ms", 0)
    if (isinstance(wait_ms, bool) or not isinstance(wait_ms, (int, float))
            or not 0 <= wait_ms <= float_info.max):
        raise ValueError("hcu_prefill_batch_wait_ms requires a finite, nonnegative number")
    return wait_ms


class IndependentScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        install_independent_pools(self.kv_cache_manager, self.kv_cache_config)
        cfg = self.vllm_config
        window_ms = _prefill_batch_wait_ms(cfg)
        kv_config = cfg.kv_transfer_config
        self._prefill_batch_wait = (window_ms / 1000 if kv_config is not None
                                    and kv_config.kv_role == "kv_producer"
                                    and cfg.parallel_config.data_parallel_size == 1 else 0)
        self._prefill_deadline = None

    def schedule(self, throttle_prefills=False):
        if self._prefill_batch_wait and self._should_wait_for_prefill():
            # Allow the engine to ingest the next arrivals. Do not reorder the
            # waiting queue or delay requests which are already holding pages.
            self._pause_state = PauseState.PAUSED_NEW
            try:
                return super().schedule(throttle_prefills)
            finally:
                self._pause_state = PauseState.UNPAUSED
        self._prefill_deadline = None
        return super().schedule(throttle_prefills)

    def _update_after_schedule(self, output):
        # SchedulerOutput is pickled to the local multiprocessing workers.
        # Capture the full allocation after scheduling and before advancing
        # num_computed_tokens. Core's cached-request payload only has deltas.
        cached = output.scheduled_cached_reqs
        config = self.vllm_config
        if (cached.req_ids and self.use_v2_model_runner
                and config.parallel_config.prefill_context_parallel_size > 1
                and (config.kv_transfer_config is None or is_layer_split_mooncake_producer(config))
                and not cached.resumed_req_ids and not any(cached.num_output_tokens)
                and not output.scheduled_spec_decode_tokens
                and not output.scheduled_encoder_inputs):
            continuations = []
            for rid, start in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
                req = self.requests[rid]
                end = start + output.num_scheduled_tokens[rid]
                if (not 0 < start < end <= req.num_prompt_tokens or req.replay_start
                        or req.prompt_token_ids is None or req.mm_features):
                    break
                block_ids = self.kv_cache_manager.get_block_ids(rid)
                continuations.append(PrefillRequest(
                    rid, start, req.num_prompt_tokens, tuple(tuple(ids) for ids in block_ids),
                    keeps_prompt_rows(req.sampling_params)))
            else:
                output.hcu_prefill_continuations = tuple(continuations)
        if (self.use_v2_model_runner and config.parallel_config.prefill_context_parallel_size > 1
                and getattr(config.model_config, "quantization", None) == "hcu_dsv41_ct_w4a8"):
            from .dsv41.prefill_tokens import compact_prefill_tokens
            compact_prefill_tokens(output.scheduled_new_reqs)
        return super()._update_after_schedule(output)

    def _should_wait_for_prefill(self):
        if (self._pause_state != PauseState.UNPAUSED or self.running or not self.waiting
                or self.kv_holding_waiting or self.deferred_waiting
                or len(self.waiting) >= self.max_num_running_reqs):
            return False
        now = time.monotonic()
        if self._prefill_deadline is None:
            self._prefill_deadline = now + self._prefill_batch_wait
        if now >= self._prefill_deadline:
            return False
        pending = 0
        for req in self.waiting:
            pending += req.num_prompt_tokens
            if pending >= self.max_num_scheduled_tokens:
                return False
        return True


class IndependentAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if _prefill_batch_wait_ms(self.vllm_config) > 0:
            raise ValueError(
                "hcu_prefill_batch_wait_ms requires synchronous scheduling. "
                "Use --no-async-scheduling or set hcu_prefill_batch_wait_ms to 0."
            )
        install_independent_pools(self.kv_cache_manager, self.kv_cache_config)

    def update_from_output(self, scheduler_output, model_runner_output):
        step = getattr(scheduler_output.kv_connector_metadata, 'hcu_pd_step', 0)
        if not step:
            return super().update_from_output(scheduler_output, model_runner_output)

        connector_scheduler = self.connector.connector_scheduler
        # A request preempted after this batch was queued can have stale output.
        # Check before Core drains its in-flight and stale token counters.
        eligible = set()
        for req_id, tokens in scheduler_output.num_scheduled_tokens.items():
            request = self.requests.get(req_id)
            if (request is not None
                    and request.status == RequestStatus.RUNNING
                    and request.num_stale_output_tokens == 0
                    and request.num_in_flight_tokens == tokens
                    and connector_scheduler.uses_prefill_handoff(request)):
                eligible.add(req_id)

        outputs = super().update_from_output(scheduler_output, model_runner_output)
        connector_scheduler.publish_prefill_handoffs(step, eligible)
        return outputs
