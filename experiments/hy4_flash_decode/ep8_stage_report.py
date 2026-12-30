# SPDX-License-Identifier: Apache-2.0
"""Analyze sparse stream-event samples, separately from service benchmarks."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from ep8_stage_events import LABEL, NAMES


def parse(lines):
    for line in lines:
        if LABEL not in line:
            continue
        _, rec = line.split(LABEL, 1)
        yield json.JSONDecoder().raw_decode(rec)[0]


def summarize(rows, live, concurrency, max_skew=1.2):
    if concurrency not in range(8, 65, 8) or not 0 < max_skew <= 1.5:
        raise ValueError("Require 1..8 requests per DP and a bounded time window")
    per = concurrency // 8
    timeline = sorted((x["wall"], x) for x in live if "error" not in x)
    if not timeline or len({x[0] for x in timeline}) != len(timeline):
        raise ValueError("No unique running request samples")
    kept = defaultdict(list)
    seen = set()
    for r in rows:
        stamp = r["time_ns"] / 1e9
        t, metrics = min(timeline, key=lambda m: abs(m[0] - stamp))
        if abs(t - stamp) > max_skew or not (
            timeline[0][0] <= stamp <= timeline[-1][0]
        ):
            continue
        if (
            metrics["num_requests_running"] != [per] * 8
            or metrics["num_requests_waiting"] != [0] * 8
        ):
            continue
        rank = r["rank"]
        if rank not in range(8) or (rank, r["step"]) in seen:
            raise ValueError("Duplicate or invalid rank sample")
        seen.add((rank, r["step"]))
        if not r["full"] or (r["requests"], r["rows"], r["padded"]) != (
            per,
            6 * per,
            6 * per,
        ):
            continue
        ts = r["ms"]
        total = r["step_ms"]
        if (
            set(ts) != set(NAMES)
            or any(not math.isfinite(v) or v < 0 for v in [*ts.values(), total])
            or total <= 0
            or abs(sum(ts.values()) - total) > 0.02
        ):
            raise ValueError("Inconsistent event intervals")
        kept[rank].append(dict(ts, step=total))
    if set(kept) != set(range(8)):
        raise ValueError("Missing balanced full-graph samples on some ranks")

    def stats(rs):
        return {
            "n": len(rs),
            "median_ms": {
                k: round(median(x[k] for x in rs), 5) for k in (*NAMES, "step")
            },
        }

    return {
        "scope": "unscored events, per-rank samples near full-concurrency observations",
        "concurrency": concurrency,
        "target_local_rows": per * 6,
        "near_balanced": len(seen),
        "kept": stats([row for rows in kept.values() for row in rows]),
        "per_rank": {r: stats(kept[r]) for r in sorted(kept)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("summary", type=Path)
    a = p.parse_args()
    meta = json.loads(a.summary.read_text())
    if (
        not meta["events"]
        or meta["valid_internal"]
        or not meta["requests_verified"]
        or not a.summary.name.endswith("_summary.json")
    ):
        raise ValueError("Need a verified diagnostic replay")
    live = a.summary.with_name(
        a.summary.name.removesuffix("_summary.json") + "_live.json"
    )
    with a.log.open(errors="replace") as f:
        print(
            json.dumps(
                summarize(parse(f), json.loads(live.read_text()), meta["concurrency"]),
                indent=2,
            )
        )
