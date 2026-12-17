# SPDX-License-Identifier: Apache-2.0
"""Optional P-only deadline estimates for synchronous AgentX PCP8 scheduling."""
from collections import Counter, deque
from math import ceil


class PrefillSLO:
    """Use monotonic local times. No client window or future trace information."""

    budget = 32768
    deadline = 20.0
    margin = 1.0  # tokenizer, frontend and return path are not measured here

    def __init__(self):
        self.stats = Counter()
        self.recent = deque()
        self.late = 0
        self.step_s = 1.0
        self.now = 0.0
        self.starts = {}
        self.bypasses = 0

    def begin(self, now):
        self.now = now
        while self.recent and self.recent[0][0] <= now - 120:
            self.late -= self.recent.popleft()[1]

    @property
    def pressure(self):
        # Intervene before reaching 10%, with a sample floor for cold starts.
        return len(self.recent) >= 32 and self.late >= 0.08 * len(self.recent)

    def observe(self, now, tokens, starts):
        elapsed = now - self.now
        if tokens >= self.budget * 0.90 and 0.01 <= elapsed <= 10:
            self.step_s += 0.125 * (elapsed - self.step_s)
        for start in starts:
            late = now - start + self.margin >= self.deadline
            self.recent.append((now, late))
            self.late += late
            self.stats["samples"] += 1
            self.stats["late"] += late

    def slack(self, start, work):
        steps = max(1, ceil(work / self.budget))
        return self.deadline - self.margin - (self.now - start) - steps * self.step_s

    def rescue(self, jobs, arrivals, known, available, req_slots):
        """Reorder only at a natural admission boundary, after the short prefix."""
        if self.bypasses >= 2:
            self.bypasses = 0
            return
        room = available
        for i, (miss, charge, req) in enumerate(jobs):
            if room < self.budget // 8 or (req_slots is not None and i >= req_slots):
                return
            if miss <= self.budget // 2:
                room -= charge
                continue
            break
        else:
            return
        if known.get(req.request_id) != arrivals[req.request_id]:
            return
        used = self.budget - room
        start = arrivals[req.request_id][2]
        if self.slack(start, used + charge) > 0:
            return
        # Prefer a job that would miss if run after this already late one.
        oldest = min(arrivals[j[2].request_id][2] for j in jobs)
        candidates = []
        for j in range(i + 1, len(jobs)):
            _, cost, other = jobs[j]
            info = arrivals[other.request_id]
            if known.get(other.request_id) != info:
                continue
            # Leave a third of capacity for arriving small jobs. Do not
            # push the oldest past the 90 s aging threshold by construction.
            delay = 1.5 * ceil((used + cost) / self.budget) * self.step_s
            if self.now - oldest + delay >= 90:
                continue
            left = self.slack(info[2], used + cost)
            if left > 0 and (self.pressure or self.slack(info[2], used + charge + cost) <= 0):
                candidates.append((cost, left, j))
        if candidates:
            jobs.insert(i, jobs.pop(min(candidates)[2]))
            self.stats["rescue"] += 1
            self.bypasses += 1

    def backfill(self, jobs, arrivals, known, remaining, slots, req_slots):
        """Use the active prompt's residual budget without adding a full step."""
        floor = max(self.budget // 8, (remaining - 1) % self.budget + 1)
        limit = self.budget - slots - (floor + 63) // 64 * 64
        room = limit
        if room <= self.budget // 2:
            return None
        picked = []
        for miss, charge, req in jobs:
            if req_slots is not None and len(picked) >= req_slots:
                break
            if charge > room or known.get(req.request_id) != arrivals[req.request_id]:
                break
            if charge > self.budget // 2:
                start = arrivals[req.request_id][2]
                slack = self.slack(start, charge)
                if slack <= 0 or slack > (ceil(remaining / self.budget) + int(self.pressure)) * self.step_s:
                    break
                picked.append(req)
                reserved = limit - room + charge
                self.stats["backfill"] += 1
                return picked, (self.budget - reserved - slots) // 64 * 64, reserved, None
            picked.append(req)
            room -= charge
        return None
