# SPDX-License-Identifier: Apache-2.0
"""DP-local V4 scheduling for colocated real-KV inference."""

import os
from copy import copy
from functools import cached_property

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

from .dsv4_decode import _IDLE_EPOCH, _IDLE_PREFILL


class DSV4DecodeScheduler(AsyncScheduler):
    """Scale the prefill budget with outstanding prompts on this rank.

    Waiting requests and ongoing prefill chunks consume the prompt budget.
    Counting established decoders as prompts makes a lone new arrival stall
    every DP peer with a large HT step. Core tracks unfinished chunks in a
    set, including removal on completion, cancellation and preemption. The
    colocated V4 profile has no async KV loads overlapping the waiting queue.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Core pads a synchronous KV hit to one complete verification
        # group before applying the per-request cap. Never split that group.
        width = 1 + self.num_spec_tokens
        if 0 < self.scheduler_config.long_prefill_token_threshold < width:
            self.scheduler_config = copy(self.scheduler_config)
            self.scheduler_config.long_prefill_token_threshold = width

    @cached_property
    def _idle_hints_enabled(self):
        # The frontend hooks are installed once at plugin activation.
        return os.getenv("HCU_VLLM_DSV4_EXACT_DP_LOAD") == "1"

    def _idle_depth(self, req):
        # Preemption requeues the same Request, but the original idle
        # wave no longer describes its peers when it resumes.
        params = req.sampling_params
        if not params or not params.extra_args or req.num_preemptions:
            return 0
        depth = params.extra_args.get(_IDLE_PREFILL)
        # An explicitly selected scheduler can run without the frontend
        # hook. In that case no request can carry a trusted depth.
        if type(depth) is not int or not self._idle_hints_enabled:
            return 0
        epoch = params.extra_args.get(_IDLE_EPOCH)
        if epoch is not None and (type(epoch) is not int or epoch <= self._dsv4_expired_epoch):
            return 0
        return depth

    _dsv4_expired_epoch = 0

    def _idle_prefill_only(self, running, waiting):
        # Only a wave with cross-rank invalidation can retain a hint
        # beyond the first chunk. Bare hints expire after one step.
        if running != len(self._inflight_prefills) or waiting != len(self.waiting):
            return False
        depth = running + waiting
        for req in self._inflight_prefills:
            if self._idle_depth(req) != depth or _IDLE_EPOCH not in req.sampling_params.extra_args:
                return False
        for req in self.waiting:
            # Core may poll between the two ADD messages. Giving the first
            # prompt a full step here would put it a whole chunk ahead.
            if self._idle_depth(req) != depth:
                return False
        return True

    _deferred_idle_batch = False

    def _partial_idle_batch(self, waiting):
        if not waiting or waiting != len(self.waiting):
            return False
        depth = self._idle_depth(next(iter(self.waiting)))
        # At depth one or two the small-chunk budget already bounds skew.
        return depth > 2 and waiting < depth

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        config = self.scheduler_config
        if not config.enable_chunked_prefill:
            return super().schedule(throttle_prefills)
        running, waiting = self.get_request_counts()
        prompts = waiting + len(self._inflight_prefills)
        threshold = self.scheduler_config.long_prefill_token_threshold
        # Core can poll between ADDs of a wide idle burst. Give it one
        # input poll before starting a partial HT step. Never defer a live
        # decoder or wait again if a peer request was cancelled.
        defer = (not running and not self._deferred_idle_batch
                 and self._partial_idle_batch(waiting))
        self._deferred_idle_batch = defer
        if not defer and (threshold <= 0 or not prompts
                or (prompts <= 2 and self._idle_prefill_only(running, waiting))):
            return super().schedule(throttle_prefills)

        # Core derives the adaptive floor from max_num_batched_tokens, not
        # max_num_scheduled_tokens. Keep worker capacity unchanged.
        budget = self.max_num_scheduled_tokens
        adaptive = self.adaptive_long_prefill_threshold
        limit = min(budget, 2 * threshold) if prompts <= 2 else budget
        chunks = len(self._inflight_prefills)
        decoders = running - chunks
        if not defer and prompts > 2 and (not decoders or not chunks):
            return super().schedule(throttle_prefills)
        if decoders and not defer:
            # Core walks RUNNING before WAITING. Keep full verification
            # groups for decoders behind long chunks, even in a wide burst.
            width = 1 + self.num_spec_tokens
            reserve = decoders * width
            if prompts <= 2:
                limit = min(budget, max(limit, reserve + prompts * width))
                share = (limit - reserve) // prompts
            else:
                share = (budget - reserve) // chunks
                # Preserve native adaptive scheduling whenever it fits.
                floor = config.max_num_batched_tokens // (running + waiting) if adaptive else 0
                if max(threshold, floor) <= share:
                    return super().schedule(throttle_prefills)
            if share < width:
                return super().schedule(throttle_prefills)
            if share < threshold or prompts > 2:
                # Keep the worker's shared SchedulerConfig untouched.
                self.scheduler_config = copy(config)
                self.scheduler_config.long_prefill_token_threshold = share
        self.max_num_scheduled_tokens = 0 if defer else limit
        self.adaptive_long_prefill_threshold = False
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.scheduler_config = config
            self.max_num_scheduled_tokens = budget
            self.adaptive_long_prefill_threshold = adaptive
