# SPDX-License-Identifier: Apache-2.0
"""Optional P-only deadline estimates for AgentX PCP8 scheduling."""
from collections import Counter, deque
from math import ceil


class PrefillSLO:
    """Use monotonic local times. No client window or future trace information."""

    budget = 32768
    deadline = 20.0
    margin = 1.0  # tokenizer, frontend and return path are not measured here

    def __init__(self, *, balance=False, headroom=False, medium=False):
        self.headroom = headroom
        self.medium = medium
        self.balance = balance
        self.stats = Counter()
        self.recent = deque()
        self.late = 0
        self.step_s = 1.0
        self.now = 0.0
        self._last_retired = None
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

    def observe_async(self, now, tokens, starts, scheduled_at):
        """Estimate service cadence from FIFO retirements, not GPU kernel time.

        An overlapping batch spends part of its lifetime behind its predecessor.
        Exclude that overlap as well as any idle gap before a new batch. An
        empty connector-only step must not move the last compute boundary.
        """
        elapsed = 0.0
        if tokens and scheduled_at is not None:
            start = scheduled_at
            if self._last_retired is not None:
                start = max(start, self._last_retired)
            elapsed = now - start
            self._last_retired = now
        self.observe(now, tokens, starts, elapsed=elapsed)

    def observe(self, now, tokens, starts, *, elapsed=None):
        if elapsed is None:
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
        left = self.deadline - self.margin - (self.now - start) - steps * self.step_s
        # A full-step EWMA cannot account for short prompts sharing future
        # steps. Only beyond four full budgets, allow 1/8 step per
        # continuation. This is a forecast, never an actual reservation.
        if self.headroom and steps > 4:
            extra = (steps - 1) * self.step_s / 8
            if 0 < left <= extra:
                self.stats["headroom_crossings"] += 1
            left -= extra
        return left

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

    def fill_continuation(self, jobs, arrivals, known, remaining, slots, req_slots):
        """Finish one viable medium prompt when a long queue blocks rescue."""
        if remaining <= self.budget or len(jobs) < 5:
            return None
        # Reserve >=8K for the active prompt and round its tail UP. Giving
        # it the rounded tail leaves an integral number of full steps or less.
        floor = max(self.budget // 4, (remaining - 1) % self.budget + 1)
        limit = self.budget - slots - (floor + 63) // 64 * 64
        if limit <= self.budget // 2:
            return None

        # Only use capacity the oldest cannot use. Keep the original plan
        # when the oldest hit was not refreshed, or the queue is too old.
        oldest = min(jobs, key=lambda j: arrivals[j[2].request_id][2])
        rid = oldest[2].request_id
        if (oldest[1] <= limit or known.get(rid) != arrivals[rid]
                or self.now - arrivals[rid][2] >= 150):
            return None
        if sum(self.now - arrivals[r.request_id][2] >= 90 for _, _, r in jobs) < 4:
            return None

        picked = []
        reserved = 0
        for _, charge, req in jobs:
            rid = req.request_id
            reserved += charge
            if (reserved > limit or known.get(rid) != arrivals[rid]
                    or (req_slots is not None and len(picked) >= req_slots)):
                return None
            picked.append(req)
            if reserved > self.budget // 2:
                # Do not split a waiting prompt or displace the short prefix.
                if self.slack(arrivals[rid][2], reserved) <= 0:
                    return None
                cap = (self.budget - reserved - slots) // 64 * 64
                self.stats["balance"] += 1
                return picked, cap, reserved, None
        return None

    def admit_medium(self, jobs, arrivals, known, remaining, slots, req_slots):
        """Use continuation slack for one viable prefill in a busy, aging queue.

        This is a local rolling load signal, not an estimate of the client's
        window index. Keep the normal policy at startup and during light load.
        """
        if remaining <= self.budget or len(jobs) < 2 or len(self.recent) < 240:
            return None

        # Preserve the minimum possible number of steps of the running job.
        # At an exact multiple of the budget there is no slack. Use the same
        # 4K minimum progress as _medium_slot, including page rounding.
        tail = (remaining - 1) % self.budget + 1
        floor = max(self.budget // 8, (tail + 63) // 64 * 64)
        limit = self.budget - slots - floor
        if limit <= self.budget // 2:
            return None

        # Start at half the aging threshold. Yield to the normal aging path
        # when the oldest fits, is unverified, or has waited a full 120 s.
        oldest = min(jobs, key=lambda j: arrivals[j[2].request_id][2])
        rid = oldest[2].request_id
        age = self.now - arrivals[rid][2]
        if (not 45 <= age < 120 or oldest[1] <= limit
                or known.get(rid) != arrivals[rid]):
            return None

        prefix = []
        used = 0
        best = None
        for miss, charge, req in jobs:
            if req_slots is not None and len(prefix) >= req_slots:
                return None
            rid = req.request_id
            obs = arrivals[rid]
            # Never bypass even one short prefill. Jobs are sorted by miss,
            # not by charge (which includes replay and speculative slots).
            if miss <= self.budget // 2:
                if known.get(rid) != obs or used + charge > limit:
                    return None
                prefix.append(req)
                used += charge
                continue
            if used + miss > limit:
                break
            if known.get(rid) != obs or used + charge > limit:
                continue
            left = self.slack(obs[2], used + charge)
            if left > 0 and (best is None or left < best[0]):
                best = (left, charge, req)
        if best is None:
            return None
        _, charge, req = best
        reserved = used + charge
        cap = (self.budget - slots - reserved) // 64 * 64
        self.stats["medium_plans"] += 1
        return prefix + [req], cap, reserved, None
