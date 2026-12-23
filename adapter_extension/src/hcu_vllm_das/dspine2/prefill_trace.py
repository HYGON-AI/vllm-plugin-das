# SPDX-License-Identifier: Apache-2.0
"""Opt-in CPU timestamps for DSpine2 producer scheduling and completion."""

from functools import wraps
import json
import logging
import os
from pathlib import Path
from time import monotonic_ns

logger = logging.getLogger(f"vllm.{__name__}")


def configure(scheduler):
    directory = os.getenv("DAS_DSPINE2_PREFILL_TRACE_DIR")
    if not directory:
        return
    rank = scheduler.vllm_config.parallel_config.data_parallel_rank
    path = Path(directory) / f"prefill-{rank}-{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a", buffering=1)
    logger.info("DSpine2 prefill trace: %s", path)

    def emit(kind, *fields):
        if not stream.closed:
            try:
                stream.write(json.dumps([kind, *fields], separators=(",", ":")) + "\n")
            except OSError:
                logger.exception("Disabling DSpine2 prefill trace")
                try:
                    stream.close()
                except OSError:
                    pass

    add = scheduler.add_request
    advance = scheduler._update_after_schedule
    update = scheduler.update_from_output

    @wraps(add)
    def enqueue(request):
        start = monotonic_ns()
        result = add(request)
        emit("enqueue", start, request.request_id, request.num_prompt_tokens)
        return result

    # The prefill delayer compiles schedule() itself. Leave it inspectable.
    @wraps(advance)
    def dispatch(scheduler_output):
        out = scheduler_output
        if out.total_num_scheduled_tokens:
            chunks = []
            for rid, count in out.num_scheduled_tokens.items():
                req = scheduler.requests[rid]
                chunks.append([rid, req.num_computed_tokens, count])
            emit("batch", monotonic_ns(), id(out), len(scheduler.waiting), chunks)
        return advance(out)

    @wraps(update)
    def complete(scheduler_output, model_runner_output):
        ready = monotonic_ns()
        result = update(scheduler_output, model_runner_output)
        if scheduler_output.total_num_scheduled_tokens:
            emit("done", ready, id(scheduler_output), monotonic_ns())
        return result

    scheduler.add_request = enqueue
    scheduler._update_after_schedule = dispatch
    scheduler.update_from_output = complete
