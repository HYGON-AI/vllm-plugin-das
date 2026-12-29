# SPDX-License-Identifier: Apache-2.0
"""Attribute uncovered intervals to enclosing graph launches, never inferred kernels."""

import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from align_tp import GPU, PROJECTION, analyze


def intervals(events, start, stop, steps):
    if steps < 1 or stop <= start:
        raise ValueError("Invalid time window")
    launches = {}
    for e in events:
        if e.get("cat") != "cuda_runtime" or e.get("name") != "hipGraphLaunch":
            continue
        corr = e.get("args", {}).get("correlation")
        if corr is None or corr in launches:
            raise ValueError("Missing or reused launch correlation")
        launches[corr] = e
    ops = sorted(
        (
            e
            for e in events
            if e.get("cat") in GPU
            and e.get("dur", 0) > 0
            and e["ts"] < stop
            and e["ts"] + e["dur"] > start
        ),
        key=lambda e: e["ts"],
    )
    if not ops:
        raise ValueError("No device events")
    end = start
    left = None
    stats = Counter()
    per_pair = defaultdict(list)
    used = set()
    for right in ops + [None]:
        begin = stop if right is None else max(start, right["ts"])
        if begin > end:
            a = (left or {}).get("args", {}).get("correlation")
            b = (right or {}).get("args", {}).get("correlation")
            length = begin - end
            stats["uncovered"] += length
            if a == b and a in launches:
                stats["same_launch"] += length
                launch = launches[a]
                stats["same_launch_cpu_overlap"] += max(
                    0.0,
                    min(begin, launch["ts"] + launch["dur"]) - max(end, launch["ts"]),
                )
                per_pair[(left["name"][:88], right["name"][:88])].append(length)
                used.add(a)
        if right is not None and right["ts"] + right["dur"] > end:
            end = right["ts"] + right["dur"]
            left = right
    top = sorted(per_pair.items(), key=lambda pair: -sum(pair[1]))
    return {
        "launches_with_gaps": len(used),
        "ms_per_cycle": {
            key: stats[key] / 1000 / steps
            for key in ("uncovered", "same_launch", "same_launch_cpu_overlap")
        },
        "within_launch_pairs": [
            {
                "preceding": k[0],
                "following": k[1],
                "count": len(v),
                "median_us": statistics.median(v),
                "ms_per_cycle": sum(v) / 1000 / steps,
            }
            for k, v in top
        ],
    }


def report(folder):
    cycles = analyze(folder, projection=True)
    steps = cycles["cycles"]
    result = {}
    for path in folder.rglob("*.pt.trace.json.gz"):
        rank = int(re.search(r"_dp0_pp0_tp([0-3])_dcp0_", path.name)[1])
        with gzip.open(path) as f:
            events = json.load(f)["traceEvents"]
        marks = sorted(
            e["ts"]
            for e in events
            if e.get("cat") == "kernel"
            and PROJECTION in e["name"]
            and e.get("dur", 0) > 0
        )
        start = cycles["ranks"][rank]["first_cycle"]
        rec = intervals(events, marks[41 * start], marks[41 * (start + steps)], steps)
        if (
            abs(
                rec["ms_per_cycle"]["uncovered"]
                - cycles["ranks"][rank]["unattributed_ms_per_cycle"]
            )
            > 1e-5
        ):
            raise ValueError("Union accounting disagrees")
        result[rank] = rec
    return {"steps": steps, "ranks": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
