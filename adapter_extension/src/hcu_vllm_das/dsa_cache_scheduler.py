# SPDX-License-Identifier: Apache-2.0
"""Native request lifetimes with an independently bounded pool per KV group."""
import os
import time
from collections import OrderedDict
from copy import copy
from sys import float_info

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator, KVCacheCoordinatorNoPrefixCache,
)
from vllm.v1.core.sched.scheduler import PauseState, Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.request import RequestStatus

from .agentx_slo import PrefillSLO
from .dsa_cache_pools import IndependentKVCacheConfig
from .dsa_prefill_pages import (
    PrefillRequest, is_layer_split_mooncake_producer, keeps_prompt_rows,
)
from .environment import DSV41_SLO_SWITCH, _flag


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


def _protect_oldest(jobs, arrivals, available, budget, max_wait, now,
                    req_slots=None, misses=None, cohort=False, known_hits=None):
    if max_wait <= 0 or available <= 0 or not jobs:
        return None
    if req_slots is not None and req_slots <= 0:
        return None
    oldest = min(range(len(jobs)), key=lambda index: arrivals[jobs[index][2].request_id][2])
    oldest_id = jobs[oldest][2].request_id
    waited = now - arrivals[oldest_id][2]
    if waited < max_wait:
        # Only advance the oldest job when a queue of large prefills has
        # already built up. Never defer a job past the normal aging check.
        if budget != 32768 or len(jobs) < 3 or jobs[-3][0] <= budget:
            return None
        # Estimate how long the earlier arrivals take in arrival order.
        # Credit one scheduling budget per second on this PCP8 workload.
        # Ignore the first third of the age limit to preserve short bursts.
        if waited < max_wait / 3:
            return None
        work = 0
        for miss, charge, req in sorted(jobs, key=lambda j: arrivals[j[2].request_id][2]):
            if miss <= budget:
                continue
            work += charge
            if now - arrivals[req.request_id][2] + work / budget >= max_wait:
                break
        else:
            return None
    if (cohort and budget == 32768 and waited >= max_wait and not misses
            and jobs[oldest][0] > budget):
        # Only allow overtakes inside a fixed arrival interval. Newer arrivals
        # cannot keep pushing the original oldest request back indefinitely.
        def verified(job):
            rid = job[2].request_id
            return known_hits is None or known_hits.get(rid) == arrivals[rid]

        def rank(idx):
            _, charge, req = jobs[idx]
            start = arrivals[req.request_id][2]
            return (start + 1.5 * charge / budget, start, idx)

        if verified(jobs[oldest]):
            cutoff = min(now - max_wait, arrivals[oldest_id][2] + 8.0)
            peers = (i for i, job in enumerate(jobs)
                     if job[0] > budget and verified(job)
                     and arrivals[job[2].request_id][2] <= cutoff)
            choice = min(peers, key=rank, default=oldest)
            if choice != oldest:
                oldest = choice
                oldest_id = jobs[choice][2].request_id
    prior_misses = 0 if misses is None else misses.get(oldest_id, 0)
    if prior_misses >= 1:
        position = 0
    else:
        allowance = min(available, budget) // 2
        slot_limit = None if req_slots is None else max(0, req_slots - 1)
        position = 0
        for miss, charge, _ in jobs[:oldest]:
            if (slot_limit is not None and position >= slot_limit) or miss > 4096 or charge > allowance:
                break
            allowance -= charge
            position += 1
        # Fit one medium job only when the protected request still has
        # a request slot and at least 4K tokens of the remaining budget.
        if position < oldest and (slot_limit is None or position < slot_limit):
            miss, charge, _ = jobs[position]
            room = min(available, budget)
            remaining = room - (room // 2 - allowance)
            young = (cohort and budget == 32768 and miss > budget // 2
                     and now - arrivals[jobs[position][2].request_id][2] < 10.0)
            if not young and miss > 4096 and charge + max(4096, budget // 8) <= remaining:
                position += 1
    if position < oldest:
        jobs.insert(position, jobs.pop(oldest))
    return oldest_id if waited >= max_wait else None


def _medium_slot(jobs, arrivals, budget, slots, page, now, age, req_slots=None, min_progress=0):
    """Admit one aged, single-step prompt past the half-step cutoff."""
    if req_slots is not None and req_slots <= 0:
        return None
    floor = max(budget // 8, min_progress)
    limit = budget - floor - slots
    medium = min((j for j in jobs if budget // 2 < j[1] <= limit
                  and now - arrivals[j[2].request_id][2] >= age),
                 key=lambda j: arrivals[j[2].request_id][2], default=None)
    if medium is None:
        return None
    # Leave space for this prompt before picking small companion prompts.
    reserved = medium[1]
    picked = []
    for job in jobs:
        if req_slots is not None and len(picked) + 1 >= req_slots:
            break
        if job[1] > budget // 2 or reserved + job[1] > limit:
            break
        picked.append(job[2])
        reserved += job[1]
    picked.append(medium[2])
    cap = (budget - reserved - slots) // page * page
    if cap < floor:
        return None
    return picked, cap, reserved


def _plan_spf(waiting, running, arrivals, budget, slots, replay, page, max_wait=0,
              req_slots=None, misses=None, allow_medium=False,
              known_hits=None, use_slack=False, fair=False, cohort=False, slo=None):
    if not isinstance(waiting, FCFSRequestQueue) or not waiting or len(running) > 1:
        return None
    jobs = []
    for req in waiting:
        observed = arrivals.get(req.request_id)
        if (observed is None or req.status != RequestStatus.WAITING or req.priority
                or req.num_computed_tokens or req.resumable or req.mm_features):
            return None
        miss = max(1, observed[0] - observed[1])
        charge = (miss + page - 1) // page * page + min(observed[1], replay) + slots
        jobs.append((miss, charge, req))
    jobs.sort(key=lambda job: job[0])
    cap = reserved = admitted = 0
    spare_medium = False
    medium_age = min(max_wait, 6.0)
    if (allow_medium and max_wait > 0 and budget == 32768
            and page == 64 and (req_slots is None or req_slots > 0)):
        now = time.monotonic()
        if fair:
            age = max((now - arrivals[req.request_id][2]
                       for miss, _, req in jobs if miss > budget), default=0.0)
            medium_age = max(max_wait - min(10.0, max_wait / 9),
                             age - min(8.0, max_wait / 10))
        # Hand control back to the mandatory aging and escalation path.
        if any(now - arrivals[j[2].request_id][2] >= max_wait for j in jobs):
            spare_medium = use_slack
            allow_medium = False
    else:
        allow_medium = False
    # A full continuation cannot admit another multi-step request. Keep
    # its spare capacity separate from the boundary aging/retry decision.
    balance = (slo if slo is not None and slo.balance and spare_medium
               and not misses and known_hits is not None
               and max_wait == 90 else None)
    medium = (slo if slo is not None and slo.medium and slo.headroom and slo.balance
              and fair and cohort and use_slack and (allow_medium or spare_medium)
              and not misses and known_hits is not None
              and budget == 32768 and page == 64 and max_wait == 90 else None)
    if (slo is not None and (misses or known_hits is None
                             or budget != 32768 or page != 64 or max_wait != 90
                             or any(slo.now - arrivals[j[2].request_id][2] >= max_wait
                                    for j in jobs))):
        slo = None
    if running:
        active, = running
        if (active.status != RequestStatus.RUNNING or active.priority or active.resumable
                or active.mm_features or active.num_output_tokens
                or not 0 < active.num_computed_tokens < active.num_prompt_tokens):
            return None
        remaining = active.num_prompt_tokens - active.num_computed_tokens
        if slo is not None and allow_medium and remaining > budget:
            plan = slo.backfill(jobs, arrivals, known_hits, remaining, slots, req_slots)
            if plan is not None:
                return plan
        if medium is not None and remaining > budget:
            plan = medium.admit_medium(jobs, arrivals, known_hits, remaining, slots, req_slots)
            if plan is not None:
                return plan
        if spare_medium and remaining > budget:
            # A continuation consuming a full step leaves no natural admission
            # boundary. Only borrow room which does not raise the lower bound on
            # the number of steps needed by that continuation. Preserve retries.
            oldest = min(jobs, key=lambda j: arrivals[j[2].request_id][2])
            rid = oldest[2].request_id
            tail = (remaining - 1) % budget + 1
            floor = ((tail + page - 1) // page) * page
            if (oldest[1] > budget // 2 and floor + slots < budget // 2
                    and not (misses and misses.get(rid, 0))):
                eligible = jobs if known_hits is None else [
                    j for j in jobs if arrivals[j[2].request_id] == known_hits[j[2].request_id]]
                plan = _medium_slot(eligible, arrivals, budget, slots, page, now,
                                    medium_age, req_slots, min_progress=floor)
                if plan is not None:
                    chosen = plan[0][-1].request_id
                    # Never pass an overdue single-step waiter with another
                    # medium prompt. An overdue multi-step waiter cannot fit.
                    if chosen == rid or oldest[0] > budget:
                        return (*plan, rid if chosen == rid else None)
            # An eligible aged medium always has first claim above.
            if balance is not None:
                plan = balance.fill_continuation(
                    jobs, arrivals, known_hits, remaining, slots, req_slots)
                if plan is not None:
                    return plan
        if allow_medium and remaining > budget:
            plan = _medium_slot(jobs, arrivals, budget, slots, page, now,
                                medium_age, req_slots)
            if plan is not None:
                return (*plan, None)
        allowance = budget // 2
        for miss, charge, _ in jobs:
            if ((req_slots is not None and admitted >= req_slots)
                    or miss >= remaining or reserved + charge > allowance):
                break
            reserved += charge
            admitted += 1
        if reserved and remaining + slots > budget - reserved:
            cap = ((budget - reserved - slots) // page) * page
            if cap <= 0 or cap < jobs[0][0]:
                return None
    protected_id = None
    if max_wait and cap:
        jobs = jobs[:admitted]
    elif max_wait:
        available = budget - remaining - slots if running else budget
        protected_id = _protect_oldest(
            jobs, arrivals, available, budget, max_wait, time.monotonic(),
            req_slots=req_slots, misses=misses, cohort=cohort,
            known_hits=known_hits,
        )
        if slo is not None and protected_id is None:
            slo.rescue(jobs, arrivals, known_hits, available, req_slots)
        if protected_id is not None and misses and misses.get(protected_id, 0) >= 2:
            jobs = [job for job in jobs if job[2].request_id == protected_id]
    return [job[2] for job in jobs], cap, reserved, protected_id


def _spf_plan(waiting, running, arrivals, budget, slots, replay, page, max_wait=0):
    plan = _plan_spf(waiting, running, arrivals, budget, slots, replay, page, max_wait)
    return None if plan is None else plan[:3]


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
        # Supply defaults locally. Legacy per-feature settings still win and
        # incompatible combinations go through the same checks as before.
        preset = _flag(DSV41_SLO_SWITCH, default=False)

        def enabled(name):
            return os.getenv(name, "1" if preset else "0") == "1"

        self._spf = (enabled("AX_TRA155_SPF")
                     and is_layer_split_mooncake_producer(cfg))
        self._spf_max_wait = 0.0
        self._spf_arrivals = OrderedDict()
        self._spf_aged_misses = {}
        self._spf_medium = self._spf and enabled("AX_SPF_MEDIUM_SLOT")
        self._spf_slack = self._spf_medium and enabled("AX_SPF_SLACK")
        self._spf_fair = self._spf_slack and enabled("AX_SPF_FAIR")
        self._spf_cohort = self._spf_fair and enabled("AX_SPF_COHORT")
        self._spf_slo = None
        if self._spf:
            self._spf_max_wait = float(os.getenv("AX_TRA158_WAIT_S", "90" if preset else "0"))
            if not 0 <= self._spf_max_wait <= 240:
                raise ValueError("AX_TRA158_WAIT_S must be between 0 and 240 seconds")
            if (os.getenv("AX_PREFIX_MODE", "probe" if preset else None) != "probe"
                    or cfg.parallel_config.prefill_context_parallel_size != 8
                    or cfg.parallel_config.data_parallel_size != 1 or not self.use_v2_model_runner
                    or self.scheduler_config.async_scheduling
                    or not self.scheduler_config.enable_chunked_prefill
                    or self.scheduler_config.long_prefill_token_threshold
                    or self.scheduler_config.policy != "fcfs"):
                raise ValueError("SPF requires a synchronous PCP8 producer with FCFS and prefix probing")

            if enabled("AX_SPF_SLO"):
                if (not self._spf_cohort
                        or self._spf_max_wait != 90 or self.need_mamba_block_aligned_split
                        or min(self.max_num_scheduled_tokens,
                               self.scheduler_config.max_num_batched_tokens) != 32768):
                    raise ValueError("AX_SPF_SLO requires cohort PCP8, 32K budget and 90s aging")
                self._spf_slo = PrefillSLO(
                    balance=enabled("AX_SPF_BALANCE"),
                    headroom=enabled("AX_SPF_HEADROOM"),
                    medium=os.getenv("AX_SPF_MEDIUM_DEADLINE") == "1",
                )

    def _prune_spf_arrivals(self):
        arrivals = self._spf_arrivals
        misses = getattr(self, "_spf_aged_misses", None)
        if len(arrivals) <= 4096:
            return
        waiting_ids = {req.request_id for req in self.waiting}
        stale = [
            rid for rid in arrivals
            if rid not in waiting_ids
            and (rid not in self.requests or self.requests[rid].is_finished())
        ]
        for rid in stale:
            arrivals.pop(rid, None)
            if misses is not None:
                misses.pop(rid, None)

    def add_request(self, request):
        if not self._spf or request.request_id in self.requests:
            return super().add_request(request)
        if getattr(self, "_spf_arrivals", None) is not None:
            self._spf_arrivals.pop(request.request_id, None)
        if getattr(self, "_spf_aged_misses", None) is not None:
            self._spf_aged_misses.pop(request.request_id, None)
        result = super().add_request(request)
        if (request.status != RequestStatus.WAITING or request.resumable
                or request.num_computed_tokens or request.mm_features):
            return result
        started = time.monotonic()
        # A prompt shorter than one cache block has no hashes, but it still
        # needs an arrival timestamp for SPF, aging and first-token accounting.
        hit = 0
        if request.block_hashes and self.kv_cache_manager.prefix_cache_lookup_enabled(request):
            coordinator = self.kv_cache_manager.coordinator
            _, hit, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        self._spf_arrivals[request.request_id] = (request.num_prompt_tokens, hit, started)
        # Arrival time and aging retries belong to each live request until
        # admission or finish. Only sweep on excess metadata, not on every
        # enqueue into a large live queue.
        if len(self._spf_arrivals) > max(4096, len(self.requests)):
            self._prune_spf_arrivals()
        return result

    def _spf_observations(self):
        # Cache eviction can turn an apparent short extend into a full prompt.
        # Recheck the oldest and shortest cached jobs, never the entire 512K queue.
        arrivals = self._spf_arrivals
        if len(self.running) > 1 or not isinstance(self.waiting, FCFSRequestQueue):
            return arrivals
        cached = []
        for req in self.waiting:
            seen = arrivals.get(req.request_id)
            if seen is None or req.status != RequestStatus.WAITING or req.num_computed_tokens:
                return arrivals
            if seen[1] > 0:
                cached.append(req)
        if not cached:
            return arrivals
        oldest = min(cached, key=lambda req: arrivals[req.request_id][2])
        cached.sort(key=lambda req: (req is not oldest,
                    req.num_prompt_tokens - arrivals[req.request_id][1]))
        estimates = {req.request_id: arrivals[req.request_id] for req in self.waiting}
        manager = self.kv_cache_manager
        for index, req in enumerate(cached):
            size, _, started = arrivals[req.request_id]
            hit = 0
            if (index < 8 and req.block_hashes
                    and manager.prefix_cache_lookup_enabled(req)):
                _, hit, _ = manager.coordinator.find_longest_cache_hit(
                    req.block_hashes, req.num_tokens - 1)
                arrivals[req.request_id] = (size, hit, started)
            # Unchecked hits cannot reserve short-job budget this step. Keep
            # their original estimate for reconsideration on later steps.
            estimates[req.request_id] = (size, hit, started)
        return estimates

    def finish_requests(self, request_ids, finished_status):
        if not getattr(self, "_spf", False):
            return super().finish_requests(request_ids, finished_status)
        if request_ids is None:
            targets = None
        elif isinstance(request_ids, str):
            targets = (request_ids,)
        else:
            targets = tuple(request_ids)
        finished = super().finish_requests(targets, finished_status)
        if RequestStatus.is_finished(finished_status):
            arrivals = getattr(self, "_spf_arrivals", None)
            misses = getattr(self, "_spf_aged_misses", None)
            slo = getattr(self, "_spf_slo", None)
            if slo is not None:
                if targets is None:
                    slo.starts.clear()
                else:
                    for rid in targets:
                        slo.starts.pop(rid, None)
            if targets is None:
                if arrivals is not None:
                    arrivals.clear()
                if misses is not None:
                    misses.clear()
            else:
                for rid in targets:
                    if arrivals is not None:
                        arrivals.pop(rid, None)
                    if misses is not None:
                        misses.pop(rid, None)
                for req in finished or ():
                    rid = getattr(req, "request_id", None)
                    if rid is not None:
                        if arrivals is not None:
                            arrivals.pop(rid, None)
                        if misses is not None:
                            misses.pop(rid, None)
        return finished

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        # A global threshold would also split the newly admitted prompt.
        limit = getattr(self, "_spf_running_limit", None)
        if limit is not None and request is limit[0]:
            num_new_tokens = min(num_new_tokens, limit[1])
        return super()._reserve_prefill_lookahead(
            request, num_computed_tokens, num_new_tokens)

    def schedule(self, throttle_prefills=False):
        slo = getattr(self, "_spf_slo", None)
        if slo is not None:
            slo.begin(time.monotonic())
        if self._prefill_batch_wait and self._should_wait_for_prefill():
            # Allow the engine to ingest the next arrivals. Do not reorder the
            # waiting queue or delay requests which are already holding pages.
            self._pause_state = PauseState.PAUSED_NEW
            try:
                return super().schedule(throttle_prefills)
            finally:
                self._pause_state = PauseState.UNPAUSED
        self._prefill_deadline = None
        if (not getattr(self, "_spf", False) or throttle_prefills
                or self._pause_state != PauseState.UNPAUSED or self.kv_holding_waiting
                or self.deferred_waiting or not self.waiting):
            return super().schedule(throttle_prefills)
        spec = self.vllm_config.speculative_config
        slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        budget = min(self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens)
        allow_medium = (
            getattr(self, "_spf_medium", False)
            and budget == 32768 and getattr(self, "_spf_max_wait", 0) > 0
            and not self.need_mamba_block_aligned_split
            and self.current_step >= getattr(self, "_spf_next_medium", 0)
        )
        max_active = getattr(self, "max_num_active_reqs", None)
        if max_active is None:
            max_active = getattr(self, "max_num_running_reqs", None)
        if max_active is None:
            max_active = getattr(self.scheduler_config, "max_num_seqs", None)
        in_flight = len(self.running) + getattr(self, "num_waiting_for_streaming_input", 0)
        req_slots = None if max_active is None else max(0, max_active - in_flight)
        plan = _plan_spf(self.waiting, self.running, self._spf_observations(), budget,
                         slots, self.prefix_replay_tokens, 64, getattr(self, "_spf_max_wait", 0),
                         req_slots=req_slots, misses=getattr(self, "_spf_aged_misses", None),
                         allow_medium=allow_medium,
                         known_hits=self._spf_arrivals,
                         use_slack=getattr(self, "_spf_slack", False),
                         fair=getattr(self, "_spf_fair", False),
                         cohort=getattr(self, "_spf_cohort", False), slo=slo)
        if plan is None:
            return super().schedule(throttle_prefills)
        ordered, cap, reserved, protected_id = plan
        medium_slot = cap > 0 and reserved > budget // 2
        config = self.scheduler_config
        original = tuple(self.waiting)
        changed = len(ordered) != len(original) or any(
            earlier is not later for earlier, later in zip(original, ordered))
        visible = {id(req) for req in ordered}
        deferred = [req for req in original if id(req) not in visible]
        if not changed and not cap:
            return self._record_spf_outcome(super().schedule(throttle_prefills), protected_id)
        try:
            if medium_slot:
                self._spf_running_limit = (self.running[0], cap)
            elif cap:
                self.scheduler_config = copy(config)
                self.scheduler_config.long_prefill_token_threshold = cap
            if changed:
                self.waiting.clear()
                self.waiting.extend(ordered)
            result = super().schedule(throttle_prefills)
            if medium_slot:
                cooldown = 5 if getattr(self, "_spf_fair", False) else 2
                self._spf_next_medium = self.current_step + cooldown
            return self._record_spf_outcome(result, protected_id)
        finally:
            if medium_slot:
                self._spf_running_limit = None
            self.scheduler_config = config
            if changed:
                self.waiting.extend(deferred)
                survivors = {id(req) for req in self.waiting}
                kept = iter(req for req in original if id(req) in survivors)
                previous = {id(req) for req in original}
                restored = [next(kept) if id(req) in previous else req for req in self.waiting]
                self.waiting.clear()
                self.waiting.extend(restored)

    def _record_spf_outcome(self, output, protected_id):
        misses = getattr(self, "_spf_aged_misses", None)
        if misses is None:
            return output
        tokens = getattr(output, "num_scheduled_tokens", None)
        new_reqs = getattr(output, "scheduled_new_reqs", None)
        if not isinstance(tokens, dict) and new_reqs is None:
            return output
        admitted = set(tokens) if isinstance(tokens, dict) else set()
        if new_reqs:
            admitted.update(req.req_id for req in new_reqs)
        for rid in admitted:
            misses.pop(rid, None)
        if protected_id is not None and protected_id not in admitted:
            misses[protected_id] = misses.get(protected_id, 0) + 1
        return output

    def _update_after_schedule(self, output):
        arrivals = getattr(self, "_spf_arrivals", None)
        misses = getattr(self, "_spf_aged_misses", None)
        if arrivals or misses:
            for request in output.scheduled_new_reqs:
                observed = self._spf_arrivals.pop(request.req_id, None)
                if observed and getattr(self, "_spf_slo", None) is not None:
                    self._spf_slo.starts[request.req_id] = observed[2]
                if misses:
                    misses.pop(request.req_id, None)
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

    def update_from_output(self, scheduler_output, model_runner_output):
        slo = getattr(self, "_spf_slo", None)
        if slo is None:
            return super().update_from_output(scheduler_output, model_runner_output)
        # Synchronous P-only proxy: first sampled output, not admission or a
        # partial chunk. Core can remove completed requests during this call.
        tokens = scheduler_output.num_scheduled_tokens
        tracked = [(rid, self.requests[rid]) for rid in tokens
                   if rid in slo.starts and rid in self.requests]
        result = super().update_from_output(scheduler_output, model_runner_output)
        starts = []
        for rid, req in tracked:
            if req.num_output_tokens and rid in slo.starts:
                starts.append(slo.starts.pop(rid))
            elif rid not in self.requests:
                slo.starts.pop(rid, None)
        slo.observe(time.monotonic(), sum(tokens.values()), starts)
        return result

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
