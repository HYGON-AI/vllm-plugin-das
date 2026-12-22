# SPDX-License-Identifier: Apache-2.0
"""Per-run scheduler budget and request receipts for the isolated PCP benchmark."""

import json
import os
import re
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

WARMUP = re.compile(r"^cmpl-(pfwarm-[0-9a-f]{32})(?:-|$)")


class PrefillAuditAsyncScheduler(AsyncScheduler):
    """Allow the benchmark client to change the next admission budget between phases."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.receipts = Path(os.environ["MINIMAX_PREFILL_SCHEDULE_AUDIT"])
        self.budget = self.receipts.with_name("prefill_admission_budget.txt")
        self.initial_limit = self.max_num_scheduled_tokens
        self.last_change = None
        self.calls = 0

    def schedule(self, *args, **kwargs):
        try:
            stamp = self.budget.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if stamp != self.last_change:
            new_limit = self.initial_limit if stamp is None else int(self.budget.read_text())
            if not 0 < new_limit <= self.initial_limit:
                raise ValueError("The benchmark budget exceeds scheduler capacity")
            self.max_num_scheduled_tokens = new_limit
            self.last_change = stamp

        plan = super().schedule(*args, **kwargs)
        self.calls += 1
        if not plan.num_scheduled_tokens:
            return plan

        starts = {r.req_id: (r.num_computed_tokens, "new") for r in plan.scheduled_new_reqs}
        resumed = plan.scheduled_cached_reqs
        for req_id, count in zip(resumed.req_ids, resumed.num_computed_tokens):
            starts[req_id] = (count, "cached")
        rows = []
        for req_id, tokens in plan.num_scheduled_tokens.items():
            computed, origin = starts.get(req_id, (None, None))
            match = WARMUP.match(req_id)
            # Preserve the prefix driver's tag and distinguish every timed
            # request, including continuations of a chunked suffix.
            rows.append(dict(id=match.group(1) if match else req_id,
                             cache_salt=self.requests[req_id].cache_salt,
                             computed=computed, origin=origin, tokens=tokens))
        receipt = dict(step=self.calls, wall_ns=time.time_ns(),
                       token_budget=self.max_num_scheduled_tokens, rows=rows)
        with self.receipts.open("a") as out:
            print(json.dumps(receipt, separators=(",", ":")), file=out)
        return plan
