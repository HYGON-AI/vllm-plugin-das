# SPDX-License-Identifier: Apache-2.0
"""Defer model-free n-gram draft tokens until the decode phase."""

import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class PhaseGatedNgramScheduler(AsyncScheduler):
    """Use Core's speculative-output quota and preserve other schedulers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spec = self.vllm_config.speculative_config
        self._gate_ngram = self.num_spec_tokens > 0 and getattr(spec, "method", None) == "ngram_gpu"
        if not self._gate_ngram:
            return

        self._minimum_generated = int(os.getenv("HCU_NGRAM_MIN_MEAN_GENERATED", "0"))
        if self._minimum_generated < 0:
            raise ValueError("HCU_NGRAM_MIN_MEAN_GENERATED must be nonnegative")
        batch_sizes = self.scheduler_config.max_num_seqs + 1
        self._without_speculation = [0] * batch_sizes
        self._with_speculation = self.dynamic_sd_lookup
        if self._with_speculation is None:
            self._with_speculation = [self.num_spec_tokens] * batch_sizes

    def schedule(self, *args, **kwargs):
        if self._gate_ngram:
            prefilling = bool(self.waiting) or any(request.is_prefill_chunk for request in self.running)
            before_threshold = (
                sum(request.num_output_tokens for request in self.running)
                < self._minimum_generated * len(self.running)
            )
            self.dynamic_sd_lookup = (
                self._without_speculation if prefilling or before_threshold else self._with_speculation
            )
        return super().schedule(*args, **kwargs)
