"""Opt-in hybrid prefill admission; no changes to installed vLLM sources.

Select with --scheduler-cls
hcu_vllm_das.qwen4.prefix_admission_scheduler.HybridPrefillAsyncScheduler.
Native scheduling, cache lookup, execution and metrics remain authoritative.
The extension reserves the *future physical peak* of admitted local prefills
and retains genuine cache hits while their consumers are queued or running. It does not fabricate
hits, allocate sequence KV eagerly, or limit context length/request count.

This adapter targets the installed 0.33 hybrid-cache interfaces. Unsupported
layouts and external KV connectors deliberately keep the native behavior.
"""
from __future__ import annotations

from copy import copy
import time
from ._front_evidence import TRACE as _spans, span as _front, row_key as _key
import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import MambaSpec


class HybridPrefillAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._span_inbox = {}
        self._das_step_fill = os.getenv("DAS_QWEN4_HT_STEP_FILL", "0") == "1"
        self._das_private_tail = os.getenv("DAS_QWEN4_HT_PRIVATE_TAIL", "0") == "1"
        self._das_merged_tails = 0
        self._das_sparse_resume = os.getenv('DAS_QWEN4_HT_SPARSE_RESUME','0') == '1'
        self._das_merged_starts = 0
        self._das_fill_plan = None
        self._das_prefix_retentions = {}
        self._das_admission_denials = 0
        self._das_native_allocate = self.kv_cache_manager.allocate_slots
        groups = self.kv_cache_manager.kv_cache_config.kv_cache_groups
        managers = self.kv_cache_manager.coordinator.single_type_managers
        self._das_local_hybrid = (
            self.connector is None
            and self.kv_cache_manager.enable_caching
            and any(isinstance(m.kv_cache_spec, MambaSpec)
                    and m.kv_cache_spec.mamba_cache_mode == "align"
                    for m in managers)
            and not any(g.host_resident for g in groups)
        )
        if self._das_local_hybrid:
            self.kv_cache_manager.allocate_slots = self._das_allocate_slots

    def _das_release_prefix(self, request_id):
        if _spans:
            self._span_inbox.pop(request_id, None)
        blocks = self._das_prefix_retentions.pop(request_id, ())
        if blocks:
            self.kv_cache_manager.block_pool.free_blocks(blocks)

    def _das_retain_prefix(self, request):
        if (not self._das_local_hybrid
                or request.request_id in self._das_prefix_retentions
                or request.num_computed_tokens
                or request.is_finished()):
            return
        hit, num_tokens, _ = self.kv_cache_manager.get_computed_blocks(request)
        if not num_tokens:
            return
        # Block tables may repeat a physical block and contain null placeholders.
        # One retention reference per physical block is sufficient per request.
        blocks = {}
        for group in hit.blocks:
            for block in group:
                if not block.is_null:
                    blocks[(id(block.pool), block.block_id)] = block
        retained = list(blocks.values())
        self.kv_cache_manager.block_pool.touch(retained)
        self._das_prefix_retentions[request.request_id] = retained

    def add_request(self, request):
        if _spans:
            begin=time.perf_counter_ns()
        is_new = request.request_id not in self.requests
        super().add_request(request)
        if is_new and request.request_id in self.requests:
            self._das_retain_prefix(request)

            if _spans and request.prompt_token_ids is not None and request.num_prompt_tokens>=4096:
                key=_key(request.prompt_token_ids)
                self._span_inbox[request.request_id]=key
                _front('admit',begin=begin,key=key,tokens=request.num_prompt_tokens,
                       dp=self.parallel_config.data_parallel_rank)

    def schedule(self, throttle_prefills: bool = False):
        if not _spans or not self._span_inbox:
            return self._plan_native(throttle_prefills)
        begin=time.perf_counter_ns()
        out=self._plan_native(throttle_prefills)
        for rid,n in out.num_scheduled_tokens.items():
            key=self._span_inbox.pop(rid,None)
            if key is not None:
                _front('first',begin=begin,key=key,tokens=n,total=out.total_num_scheduled_tokens,
                       dp=self.parallel_config.data_parallel_rank)
        return out

    def _plan_native(self, throttle_prefills: bool = False):
        if self._das_local_hybrid:
            # A request with a cold arrival may find a real hit after another
            # request finishes. Retain it before the native admission loop.
            for request in self.waiting:
                self._das_retain_prefix(request)
        if not self._das_step_fill or throttle_prefills:
            return super().schedule(throttle_prefills)
        plan = self._das_make_fill_plan()
        if plan is None:
            return super().schedule(throttle_prefills)
        # Raise only the scheduler's per-request ceiling for this call. The
        # native splitter still sees the unmodified hybrid cache policy.
        original = self.scheduler_config
        local = copy(original)
        local.long_prefill_token_threshold = plan['cap']
        self._das_fill_plan = plan
        self.scheduler_config = local
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self.scheduler_config = original
            self._das_fill_plan = None
        if out.num_scheduled_tokens:
            print('DAS_STEP_FILL', self.parallel_config.data_parallel_rank,
                  plan['floor'], plan['n'], list(out.num_scheduled_tokens.values()), flush=True)
        return out

    def _das_make_fill_plan(self):
        cfg = self.scheduler_config
        parallel = self.parallel_config
        if not (self._das_local_hybrid and self.need_mamba_block_aligned_split
                and self.adaptive_long_prefill_threshold
                and cfg.long_prefill_token_threshold == 64
                and self.cache_config.block_size == 2144
                and cfg.max_num_batched_tokens == self.max_num_scheduled_tokens == 8192
                and parallel.data_parallel_size == 2
                and parallel.tensor_parallel_size == 1 and parallel.enable_expert_parallel
                and parallel.all2all_backend == 'deepep_high_throughput'
                and not self.kv_holding_waiting and self.ec_connector is None):
            return None
        nr, nw = self.get_request_counts()
        if nr + nw > 128 or nr + nw < 2:
            return None
        active = set()
        for req in (*self.running, *self.waiting):
            if (req.max_tokens != 1 or req.num_prompt_tokens <= self.cache_config.block_size
                    or req.num_output_tokens or req.has_encoder_inputs):
                return None
            # AsyncScheduler can still hold the previous step's completed
            # prefill until its sampled token arrives. Only exclude it when
            # the engine's own max_tokens guard guarantees it will be skipped.
            if req.num_computed_tokens >= req.num_prompt_tokens:
                placeholders = req.num_output_placeholders
                if (placeholders > 0 and req.num_computed_tokens + 2 - placeholders
                        >= req.num_prompt_tokens + req.max_tokens):
                    continue
                return None
            active.add(req.request_id)
        n = len(active)
        if not 1 <= n <= 96:
            return None
        spec = self.vllm_config.speculative_config
        draft = spec.max_num_new_slots_for_drafting if spec is not None else 0
        remaining = cfg.max_num_batched_tokens - n * draft
        unit = self.hash_block_size
        # When only a few requests can advance, a pair of full native blocks
        # can fit. Never bypass intermediate stops selected by the engine.
        cap = self.cache_config.block_size * (2 if n <= 4 else 1)
        minimum = max(unit, cfg.long_prefill_token_threshold)
        floor = max(minimum, remaining // (2 * n * unit) * unit)
        if 5 <= n <= 10:
            floor = minimum
        # The async scheduler includes in-flight output-only placeholders in
        # its adaptive divisor. They cannot use prefill tokens. If there is
        # exactly one eligible, retained continuation, restore the regular
        # single-request cap. No change to the splitter or cache stops.
        if n == 1:
            if not active.issubset(self._das_prefix_retentions):
                return None
            cap = remaining
        if n * floor > remaining:
            return None
        return dict(native=cfg, remaining=remaining, pending=active, n=n, floor=floor, cap=cap)

    def _mamba_block_aligned_split(self, request, num_new_tokens,
                                   num_new_local_computed_tokens=0,
                                   num_external_computed_tokens=0):
        plan = self._das_fill_plan
        native = super()._mamba_block_aligned_split
        if plan is None:
            granted = native(request, num_new_tokens, num_new_local_computed_tokens,
                             num_external_computed_tokens)
            return self._das_final_grant(request, num_new_tokens, granted,
                                         num_new_local_computed_tokens,
                                         num_external_computed_tokens)
        # Never extend an allocation beyond the engine's budget. Give every
        # unvisited request a protected slice, then let FCFS requests take
        # the configured cap. A mandatory stop returns surplus immediately.
        pending = plan['pending']
        if request.request_id in pending:
            pending.remove(request.request_id)
            available = plan['remaining'] - len(pending) * plan['floor']
            num_new_tokens = min(num_new_tokens, max(0, available))
        else:
            # A retry/preemption was not part of this step's active set.
            num_new_tokens = min(num_new_tokens, plan['native'].long_prefill_token_threshold)
        local = self.scheduler_config
        self.scheduler_config = plan['native']
        try:
            granted = native(request, num_new_tokens, num_new_local_computed_tokens,
                             num_external_computed_tokens)
        finally:
            self.scheduler_config = local
        granted = self._das_final_grant(request, num_new_tokens, granted,
                                        num_new_local_computed_tokens,
                                        num_external_computed_tokens)
        plan['remaining'] -= granted
        return granted

    def _das_final_grant(self, request, budget, granted, local_hit, external_hit):
        if local_hit and getattr(self, '_das_sparse_resume', False):
            return self._das_sparse_resume_grant(request, budget, granted, local_hit, external_hit)
        # Opt-in sparse retention: omit only an unshared, partial last-page
        # snapshot on a local, already prefix-hit one-token prefill. Never
        # expose an intermediate hash for the final state. A later exact
        # repeat may have to replay the private tail from the last full page.
        if (not getattr(self, "_das_private_tail", False) or granted <= 0
                or budget <= granted or local_hit or external_hit
                or not self._das_local_hybrid or not self.mamba_partial_cache_hit
                or self.mamba_has_prefill_checkpoint_blocks or self.use_eagle_block_drop
                or request.request_id not in self._das_prefix_retentions
                or self.ec_connector is not None or request.num_preemptions
                or request.num_output_tokens or request.num_output_placeholders
                or request.max_tokens != 1 or request.has_encoder_inputs
                or request.num_tokens != request.num_prompt_tokens):
            return granted
        pc = self.parallel_config
        if (pc.data_parallel_size != 2 or pc.tensor_parallel_size != 1
                or not pc.enable_expert_parallel or pc.all2all_backend != 'deepep_high_throughput'):
            return granted
        start, end = request.num_computed_tokens, request.num_prompt_tokens
        page, unit = self.cache_config.block_size, self.hash_block_size
        coord = self.kv_cache_manager.coordinator
        if (not start or start + budget != end or start // page != end // page
                or not end % page or end % unit or budget - granted != unit
                or self.num_hash_lookahead_tokens != 1
                or request.shared_prefix_boundary > start
                or coord.retention_interval != 0 or not coord.enable_partial_hash_hits):
            return granted
        # The native publisher only keys partial Mamba state at the exact
        # tail or shared junction. A final position in the same private page
        # produces no new full page and is neither of those positions.
        for i, manager in enumerate(coord.single_type_managers):
            if isinstance(manager.kv_cache_spec, MambaSpec):
                if (manager.mamba_cache_mode != "align" or manager.block_size != page
                        or manager.kv_cache_spec.num_prefill_checkpoint_blocks != 0
                        or request.request_id in manager._checkpoints
                        or coord.get_num_cacheable_tokens(end, i) != end):
                    return granted
        self._das_merged_tails += 1
        if self._das_merged_tails <= 3 or not self._das_merged_tails % 32:
            print('DAS_HT_PRIVATE_TAIL', pc.data_parallel_rank, self._das_merged_tails,
                  start, start + granted, end, flush=True)
        return budget

    def _free_request(self, request, delay_free_blocks=False):
        # Also covers aborting a queued request: no leaked retention references.
        self._das_release_prefix(request.request_id)
        return super()._free_request(request, delay_free_blocks)

    def _das_future_blocks(self, candidate_blocks):
        remaining = 0
        for request in self.running:
            # Newly admitted requests in this same scheduler step have not yet
            # had is_prefill_chunk updated. Use token progress, not that flag.
            if request.num_computed_tokens >= request.num_prompt_tokens:
                continue
            full = min(request.num_tokens, self.max_model_len)
            future = min(full + 1 + self.num_spec_tokens
                         + self.vllm_config.num_lookahead_tokens,
                         self.max_model_len)
            for group_id, manager in enumerate(
                    self.kv_cache_manager.coordinator.single_type_managers):
                spec = manager.kv_cache_spec
                if isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align":
                    # Native Mamba admission estimates its next allocation, not
                    # the remaining physical state/scratch peak. Null table
                    # entries and shared states are not private scratch space.
                    shared = {b.block_id for b in candidate_blocks[group_id]
                              if not b.is_null}
                    private = {b.block_id for b in
                               manager.req_to_blocks.get(request.request_id, ())
                               if not b.is_null and b.ref_cnt == 1
                               and b.block_id not in shared}
                    peak = spec.max_memory_usage_bytes(self.vllm_config) // spec.page_size_bytes
                    remaining += max(peak - len(private), 0)
                else:
                    remaining += manager.get_num_blocks_to_allocate(
                        request.request_id, future, [],
                        request.num_computed_tokens, request.num_computed_tokens,
                        full, apply_admission_cap=True,
                        prefill_end=request.num_prompt_tokens)
        return remaining

    def _das_required_blocks(self, request, kwargs):
        new_blocks = kwargs.get("new_computed_blocks")
        candidate = (new_blocks.blocks if new_blocks is not None else
                     self.kv_cache_manager.empty_kv_cache_blocks.blocks)
        full = min(request.num_tokens, self.max_model_len)
        future = min(full + 1 + self.num_spec_tokens
                     + self.vllm_config.num_lookahead_tokens,
                     self.max_model_len)
        computed = request.num_computed_tokens + kwargs.get("num_new_computed_tokens", 0)
        needed = self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id, num_tokens=future,
            new_computed_blocks=candidate,
            num_encoder_tokens=kwargs.get("num_encoder_tokens", 0),
            total_computed_tokens=computed,
            num_local_computed_tokens=computed,
            num_tokens_main_model=full, apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1))
        return needed + self._das_future_blocks(candidate)

    def _das_pending_cow_credit(self, kwargs):
        """Count the private Mamba destination already paid for in this step.

        In the 0.33 partial-hit path _apply_cow replaces the source in
        req_to_blocks and gives the destination a second, temporary copy
        reference. This does not require another future physical block.
        Never mutate ref counts, free memory, or bypass native allocation.
        Only correct an otherwise denied admission on the isolated P path.
        """
        if (self._das_fill_plan is None or not self._das_local_hybrid
                or not self.mamba_partial_cache_hit or self.use_eagle_block_drop
                or self.mamba_has_prefill_checkpoint_blocks
                or self.kv_cache_manager.coordinator.retention_interval != 0):
            return 0
        fresh = kwargs.get('new_computed_blocks')
        if fresh is None or not kwargs.get('num_new_computed_tokens', 0):
            return 0
        credit = 0
        for gid, manager in enumerate(self.kv_cache_manager.coordinator.single_type_managers):
            spec = manager.kv_cache_spec
            if not (isinstance(spec, MambaSpec) and spec.mamba_cache_mode == 'align'
                    and not spec.num_prefill_checkpoint_blocks):
                continue
            pending = getattr(manager, '_pending_cow_copies', ())
            if not pending:
                continue
            # The destination must appear once as a pending private copy,
            # not as a retained/cached source or as a candidate's hit.
            by_dst = {id(dst): src for src, dst in pending}
            if len(by_dst) != len(pending):
                continue
            hit = {b.block_id for b in fresh.blocks[gid] if not b.is_null}
            peak = spec.max_memory_usage_bytes(self.vllm_config) // spec.page_size_bytes
            for r in self.running:
                pos = r.num_computed_tokens
                if (not 0 < pos < r.num_prompt_tokens or pos % manager.block_size == 0
                        or r.num_preemptions or r.num_output_tokens or r.max_tokens != 1
                        or r.request_id not in self._das_prefix_retentions):
                    continue
                blocks = manager.req_to_blocks.get(r.request_id, ())
                idx = pos // manager.block_size
                if idx >= len(blocks):
                    continue
                dst = blocks[idx]
                src = by_dst.get(id(dst))
                if (src is None or src is dst or dst.ref_cnt != 2 or dst.is_null
                        or src.is_null or src.pool is not dst.pool
                        or dst.block_id in hit or dst.block_hash is not None
                        or not any(b is src for b in self._das_prefix_retentions[r.request_id])):
                    continue
                private = {b.block_id for b in blocks if not b.is_null
                           and b.ref_cnt == 1 and b.block_id not in hit}
                if len(private) < peak:
                    credit += 1
                    del by_dst[id(dst)]
        return credit

    def _das_allocate_slots(self, request, *args, **kwargs):
        if kwargs.get("full_sequence_must_fit", False):
            required = self._das_required_blocks(request, kwargs)
            pool = self.kv_cache_manager.block_pool
            if required > pool.get_num_free_blocks() and not self.running:
                # Unrelated large cached prefixes must not deadlock the head
                # request. Let native LRU reclaim other queued retentions if
                # there is no running prefill that can make forward progress.
                for request_id in list(self._das_prefix_retentions):
                    if request_id != request.request_id:
                        self._das_release_prefix(request_id)
                required = self._das_required_blocks(request, kwargs)
            if required > pool.get_num_free_blocks() and self.running:
                credit = self._das_pending_cow_credit(kwargs)
                if credit:
                    print('DAS_HT_PENDING_COW', self.parallel_config.data_parallel_rank,
                          len(self.running), required, pool.get_num_free_blocks(), credit,
                          flush=True)
                    required -= credit
            if required > pool.get_num_free_blocks():
                self._das_admission_denials += 1
                return None
        result = self._das_native_allocate(request, *args, **kwargs)
        # Keep the hit until request completion, not just admission. In an
        # aligned Mamba group the runner releases its old prefix state after
        # advancing; without this retention even a C32 replenished stream can
        # lose its shared checkpoint before subsequent clients arrive.
        return result

    def _das_sparse_resume_grant(self, request, budget, granted, start, external_hit):
        # Limit this path to a NEW, local-only, partial-page APC hit with room
        # to reach the final whole page in this step. The running state moves
        # from the CoW destination to that final state via V2's native precopy.
        # Do not cross an interior checkpoint if a manager would publish it.
        if (not self._das_local_hybrid or not self.mamba_partial_cache_hit
                or self.mamba_has_prefill_checkpoint_blocks or self.use_eagle_block_drop
                or self.num_hash_lookahead_tokens != 1 or not self.use_v2_model_runner
                or self.ec_connector is not None or external_hit or request.num_computed_tokens
                or request.num_preemptions or request.num_output_tokens or request.num_output_placeholders
                or request.num_tokens != request.num_prompt_tokens or request.max_tokens != 1
                or request.has_encoder_inputs or request.shared_prefix_boundary > start
                or request.request_id not in self._das_prefix_retentions
                or granted <= 0 or budget <= granted):
            return granted
        pc = self.parallel_config
        if (pc.data_parallel_size != 2 or pc.tensor_parallel_size != 1
                or not pc.enable_expert_parallel or pc.all2all_backend != 'deepep_high_throughput'):
            return granted
        page = self.cache_config.block_size
        final = request.num_prompt_tokens
        end = (final - self.num_hash_lookahead_tokens) // page * page
        first, last = start // page, end // page - 1
        if (start % page == 0 or start % self.hash_block_size != 0
                or start + granted != (first + 1) * page
                or last <= first or end > start + budget or start + budget >= final
                or end >= final - self.hash_block_size):
            return granted
        from vllm.v1.core.kv_cache_coordinator import replay_boundaries
        coord = self.kv_cache_manager.coordinator
        if (coord.retention_interval != 0 or not coord.enable_partial_hash_hits
                or coord.scheduler_block_size != page or coord.drop_eagle_group_ids):
            return granted
        boundaries = list(replay_boundaries(final, page, use_eagle=False))
        if request.shared_prefix_boundary:
            boundaries.append(request.shared_prefix_boundary)
        groups = 0
        for i, manager in enumerate(coord.single_type_managers):
            spec = manager.kv_cache_spec
            if not isinstance(spec, MambaSpec):
                continue
            if (manager.mamba_cache_mode != 'align' or manager.block_size != page
                    or spec.num_prefill_checkpoint_blocks != 0 or manager.dcp_world_size != 1
                    or request.request_id in manager._checkpoints or manager.use_eagle
                    or manager.cache_hit_alignment_tokens != self.hash_block_size
                    or coord.get_num_cacheable_tokens(end, i) != end):
                return granted
            mask = manager.reachable_block_mask(first, last + 1, self.hash_block_size,
                    spec, use_eagle=False, retention_interval=coord.retention_interval,
                    reachable_boundaries=boundaries, dcp_world_size=1)
            if mask is None or not mask[-1] or any(mask[:-1]):
                return granted
            groups += 1
        if groups != 4:
            return granted
        # Per-engine opt-in only after a diagnostic pair, never selected by
        # request ID, token content, actual batch size or benchmark label.
        study = os.environ.get('W4A8_LONG_PROMPT_EXPERIMENT_ROOT')
        if not study or not os.path.isfile(os.path.join(study, 'telemetry',
                'sparse-resume-dp%d.on' % pc.data_parallel_rank)):
            return granted
        self._das_merged_starts += 1
        if self._das_merged_starts <= 12:
            print('DAS_HT_SPARSE_RESUME', pc.data_parallel_rank, start, start+granted, end, flush=True)
        return end - start
