# SPDX-License-Identifier: Apache-2.0
"""Sample complete local EP8 decode steps without synchronizing the workers."""

import itertools
import json
import time
from collections import deque
from functools import wraps

LABEL = "FLASH_D8_TIMES "
POINTS = ("start", "batch", "verify", "sample", "propose", "proposed", "output", "next")
NAMES = ("prepare", "forward", "sample", "handoff", "draft", "post", "gap")


class Recorder:
    def __init__(self, rank, event, emit, every=12):
        if rank not in range(8) or every < 1:
            raise ValueError("Bad EP8 timer settings")
        self.rank = rank
        self.emit = emit
        self.event = event
        self.every = every
        self.seen = 0
        self.active = None
        self.pending = None
        self.ready = deque()
        self.batch = None

    def drain(self):
        while self.ready and self.ready[0][1][-1].query():
            info, events = self.ready.popleft()
            delta = [a.elapsed_time(b) for a, b in itertools.pairwise(events)]
            self.emit(
                dict(
                    info,
                    ms=dict(zip(NAMES, delta)),
                    step_ms=events[0].elapsed_time(events[-1]),
                )
            )

    def mark(self, name):
        if self.active is None:
            return
        _, stamps = self.active
        if len(stamps) >= len(POINTS) or POINTS[len(stamps)] != name:
            self.active = None
            return
        event = self.event()
        event.record()
        stamps.append(event)

    def start(self, sched, dummy):
        self.active = self.pending
        self.pending = None
        if self.active is not None:
            self.mark("next")
            if self.active is not None:
                self.ready.append(self.active)
            self.active = None
        self.drain()
        if dummy or len(self.ready) >= 8:
            return
        drafts = sched.scheduled_spec_decode_tokens
        if not drafts or sched.total_num_scheduled_tokens != len(drafts) * 6:
            return
        self.seen += 1
        if self.seen % self.every != 1 % self.every or not all(
            len(v) == 5 for v in drafts.values()
        ):
            return
        self.active = (
            {
                "rank": self.rank,
                "step": self.seen,
                "time_ns": time.time_ns(),
                "requests": len(drafts),
            },
            [],
        )
        self.mark("start")

    def describe(self, batch, full):
        if self.active is None:
            return
        info = self.active[0]
        if batch.num_reqs != info["requests"] or batch.num_tokens != batch.num_reqs * 6:
            self.active = None
            return
        info.update(
            rows=int(batch.num_tokens),
            padded=int(batch.num_tokens_after_padding),
            full=bool(full),
        )
        self.mark("batch")

    def end(self):
        self.mark("output")
        self.pending, self.active = self.active, None


def instrument(runner, execute, recorder):
    """Patch only this diagnostic runner, preserving results and argument order."""
    if (
        hasattr(runner, "_flash_d8_sample")
        or runner.dp_size != 8
        or runner.speculator is None
    ):
        raise RuntimeError("Require a fresh EP8 DFly runner")
    timing = runner.step_timing
    original = timing.record_batch
    finish = runner.sample_tokens
    choose = runner.sample
    proposal = runner.speculator.propose

    @wraps(execute)
    def measured(*args, **kwargs):
        sched = kwargs["scheduler_output"] if "scheduler_output" in kwargs else args[0]
        dummy = kwargs.get("dummy_run", args[2] if len(args) > 2 else False)
        profile = kwargs.get("is_profile", args[4] if len(args) > 4 else False)
        recorder.start(sched, dummy or profile)
        result = execute(*args, **kwargs)
        recorder.mark("verify")
        return result

    @wraps(original)
    def describe(batch, full):
        result = original(batch, full)
        recorder.describe(batch, full)
        return result

    @wraps(choose)
    def measured_sample(*args, **kwargs):
        result = choose(*args, **kwargs)
        recorder.mark("sample")
        return result

    @wraps(proposal)
    def measured_propose(*args, **kwargs):
        recorder.mark("propose")
        result = proposal(*args, **kwargs)
        recorder.mark("proposed")
        return result

    @wraps(finish)
    def complete(*args, **kwargs):
        result = finish(*args, **kwargs)
        recorder.end()
        return result

    timing.record_batch = describe
    runner.sample = measured_sample
    runner.sample_tokens = complete
    runner.speculator.propose = measured_propose
    runner._flash_d8_sample = recorder
    return measured


def install(runner, execute):
    import torch

    def emit(record):
        print(
            LABEL + json.dumps(record, allow_nan=False, separators=(",", ":")),
            flush=True,
        )

    sampler = Recorder(
        runner.dp_rank, lambda: torch.cuda.Event(enable_timing=True), emit
    )
    measured = instrument(runner, execute, sampler)
    print("FLASH_D8_TIMER_ENABLED", runner.dp_rank, flush=True)
    return measured
