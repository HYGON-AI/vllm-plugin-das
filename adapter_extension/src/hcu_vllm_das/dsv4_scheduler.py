# SPDX-License-Identifier: Apache-2.0
"""DP-local V4 scheduling for colocated real-KV inference."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput


class DSV4DecodeScheduler(AsyncScheduler):
    """Scale the prefill budget with outstanding prompts on this rank.

    Waiting requests and ongoing prefill chunks consume the prompt budget.
    Counting established decoders as prompts makes a lone new arrival stall
    every DP peer with a large HT step. Core tracks unfinished chunks in a
    set, including removal on completion, cancellation and preemption. The
    colocated V4 profile has no async KV loads overlapping the waiting queue.
    """

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        _, waiting = self.get_request_counts()
        prompts = waiting + len(self._inflight_prefills)
        threshold = self.scheduler_config.long_prefill_token_threshold
        if threshold <= 0 or not 0 < prompts <= 2:
            # Pure decode has no prefill budget to adjust. A burst needs
            # Core's adaptive share of the full worker budget.
            return super().schedule(throttle_prefills)

        # Core derives the adaptive floor from max_num_batched_tokens, not
        # max_num_scheduled_tokens. Keep worker capacity unchanged.
        budget = self.max_num_scheduled_tokens
        adaptive = self.adaptive_long_prefill_threshold
        self.max_num_scheduled_tokens = min(budget, 2 * threshold)
        self.adaptive_long_prefill_threshold = False
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = budget
            self.adaptive_long_prefill_threshold = adaptive
