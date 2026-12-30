# SPDX-License-Identifier: Apache-2.0
"""Compare the timing of client stream events with outstanding first-token waits."""

import argparse
import json
from bisect import bisect_left
from math import isfinite
from pathlib import Path
from statistics import mean


class Timeline:
    def __init__(self, spans):
        merged = []
        for a, b in sorted(spans):
            if a > b:
                raise ValueError("Negative time interval")
            if a == b:
                continue
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(b, merged[-1][1])
            else:
                merged.append([a, b])
        self.start = [a for a, b in merged]
        self.end = [b for a, b in merged]
        self.area = [0.0]
        for a, b in merged:
            self.area.append(self.area[-1] + b - a)

    def before(self, t):
        idx = bisect_left(self.start, t)
        if not idx:
            return 0.0
        return self.area[idx] + min(0.0, t - self.end[idx - 1])

    def intersects(self, a, b):
        idx = bisect_left(self.start, b)
        return b > a and idx > 0 and a < self.end[idx - 1]


def describe(times):
    times = sorted(times)

    def percent(q):
        if not times:
            return None
        return round(1000 * times[int((len(times) - 1) * q)], 3)

    return {
        "events": len(times),
        "median_ms": percent(0.5),
        "p99_ms": percent(0.99),
        "max_ms": percent(1.0),
        "sum_request_ms": round(sum(times) * 1e3, 3),
    }


def analyze(record, cutoff_ms=100.0):
    n = record["completed"]
    fields = ["start_times", "ttfts", "output_lens", "itls"]
    if (
        n <= 0
        or record.get("failed", 0)
        or any(record.get("errors", []))
        or any(len(record[k]) != n for k in fields)
    ):
        raise ValueError("Only complete, aligned client reports are supported")
    if not isfinite(cutoff_ms) or cutoff_ms <= 0:
        raise ValueError("Invalid cutoff")
    starts = record["start_times"]
    if not all(isfinite(v) for v in starts):
        raise ValueError("Non-finite times")
    rows = []
    for start, ttft, out, itls in zip(*(record[k] for k in fields)):
        if (
            not isfinite(ttft)
            or ttft < 0
            or out <= 1
            or not itls
            or any(not isfinite(v) or v < 0 for v in itls)
        ):
            raise ValueError("Invalid stream")
        rows.append((start, start + ttft, out, itls))
    pending = Timeline((a, b) for a, b, _, _ in rows)
    total = []
    long_share = []
    exact_share = []
    gaps = {k: [] for k in ("pending", "free", "long_pending", "long_free")}
    end = max(starts)
    for _, t, out, itls in rows:
        longest = exact = 0.0
        for gap in itls:
            stop = t + gap
            wait = pending.intersects(t, stop)
            group = "pending" if wait else "free"
            gaps[group].append(gap)
            if gap * 1000 >= cutoff_ms:
                gaps["long_" + group].append(gap)
                longest += gap
            if wait:
                exact += max(0.0, min(gap, pending.before(stop) - pending.before(t)))
            t = stop
        end = max(t, end)
        scale = 1000 / (out - 1)
        total.append(sum(itls) * scale)
        long_share.append(longest * scale)
        exact_share.append(exact * scale)
    tpot = mean(total)
    if (
        not isfinite(record["mean_tpot_ms"])
        or abs(record["mean_tpot_ms"] - tpot) > 0.005
        or end <= min(starts)
    ):
        raise ValueError("Event intervals do not reconstruct reported mean TPOT")
    return dict(
        requests=n,
        threshold_ms=cutoff_ms,
        mean_tpot_ms=round(tpot, 4),
        mean_ttft_ms=round(mean(record["ttfts"]) * 1000, 3),
        pending_episodes=len(pending.start),
        pending_wall_pct=round(100 * pending.area[-1] / (end - min(starts)), 3),
        overlap_per_token_ms=round(mean(exact_share), 4),
        long_gaps_per_token_ms=round(mean(long_share), 4),
        **{k: describe(v) for k, v in gaps.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--cutoff-ms", type=float, default=100.0)
    args = p.parse_args()
    for path in args.reports:
        result = analyze(json.loads(path.read_text()), args.cutoff_ms)
        print(json.dumps(dict(report=path.name, **result)))


if __name__ == "__main__":
    main()
