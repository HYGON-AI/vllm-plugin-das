# SPDX-License-Identifier: Apache-2.0
"""Coalesce the first burst of long GLM-5.3 PCP prefills after an idle period."""

from time import monotonic

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import RequestStatus


class Glm53PrefillBurstScheduler(AsyncScheduler):
    prefill_burst_window_seconds = 0.025

    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        p = vllm_config.parallel_config
        text = vllm_config.model_config.hf_text_config
        if (getattr(text, "model_type", None) != "glm5_next_text"
                or (p.tensor_parallel_size, p.prefill_context_parallel_size,
                    p.data_parallel_size) != (1, 8, 1)
                or self.connector is not None or self.ec_connector is not None):
            raise ValueError("GLM-5.3 idle prefill batching requires single-node PCP8 without connectors")
        self._prefill_burst_deadline = None

    def schedule(self, throttle_prefills=False):
        if (not self.running and not self.kv_holding_waiting
                and 0 < len(self.waiting) < self.max_num_running_reqs
                and not self.has_finished_requests()):
            request = self.waiting.peek_request()
            if (request.status == RequestStatus.WAITING
                    and request.num_prompt_tokens >= self.max_num_scheduled_tokens):
                now = monotonic()
                if self._prefill_burst_deadline is None:
                    self._prefill_burst_deadline = now + self.prefill_burst_window_seconds
                if now < self._prefill_burst_deadline:
                    # The engine drains its input queue before the next step.
                    return SchedulerOutput.make_empty()
        self._prefill_burst_deadline = None
        return super().schedule(throttle_prefills)
