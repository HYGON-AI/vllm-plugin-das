# SPDX-License-Identifier: Apache-2.0
"""DP-local V4 scheduling for colocated real-KV inference."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

from .dsv4_decode import _IDLE_PREFILL


class DSV4DecodeScheduler(AsyncScheduler):
    """Scale the prefill budget with outstanding prompts on this rank.

    Waiting requests and ongoing prefill chunks consume the prompt budget.
    Counting established decoders as prompts makes a lone new arrival stall
    every DP peer with a large HT step. Core tracks unfinished chunks in a
    set, including removal on completion, cancellation and preemption. The
    colocated V4 profile has no async KV loads overlapping the waiting queue.
    """

    def _idle_prefill_only(self, running, waiting):
        # A local queue alone cannot tell whether a peer is decoding.
        # Check the frontend hint for every prompt, including ongoing chunks.
        if running != len(self._inflight_prefills) or waiting != len(self.waiting):
            return False
        depth = running + waiting
        for req in (*self._inflight_prefills, *self.waiting):
            params = req.sampling_params
            if not params or not params.extra_args:
                return False
            # Core may poll between the two ADD messages. Giving the first
            # prompt a full step here would put it a whole chunk ahead.
            hint = params.extra_args.get(_IDLE_PREFILL)
            if type(hint) is not int or hint != depth:
                return False
        return True

    _deferred_idle_batch = False

    def _partial_idle_batch(self, waiting):
        if not waiting or waiting != len(self.waiting):
            return False
        params = next(iter(self.waiting)).sampling_params
        if not params or not params.extra_args:
            return False
        depth = params.extra_args.get(_IDLE_PREFILL)
        # At depth one or two the small-chunk budget already bounds skew.
        return type(depth) is int and depth > 2 and waiting < depth

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        running, waiting = self.get_request_counts()
        prompts = waiting + len(self._inflight_prefills)
        threshold = self.scheduler_config.long_prefill_token_threshold
        # Core can poll between ADDs of a wide idle burst. Give it one
        # input poll before starting a partial HT step. Never defer a live
        # decoder or wait again if a peer request was cancelled.
        defer = (not running and not self._deferred_idle_batch
                 and self._partial_idle_batch(waiting))
        self._deferred_idle_batch = defer
        if not defer and (threshold <= 0 or not 0 < prompts <= 2
                or self._idle_prefill_only(running, waiting)):
            # Pure decode has no prefill budget to adjust. A burst needs
            # Core's adaptive share of the full worker budget.
            return super().schedule(throttle_prefills)

        # Core derives the adaptive floor from max_num_batched_tokens, not
        # max_num_scheduled_tokens. Keep worker capacity unchanged.
        budget = self.max_num_scheduled_tokens
        adaptive = self.adaptive_long_prefill_threshold
        self.max_num_scheduled_tokens = 0 if defer else min(budget, 2 * threshold)
        self.adaptive_long_prefill_threshold = False
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = budget
            self.adaptive_long_prefill_threshold = adaptive
