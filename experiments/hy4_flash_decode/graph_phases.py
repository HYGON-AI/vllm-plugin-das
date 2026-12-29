# SPDX-License-Identifier: Apache-2.0
"""Report GPU spans by graph launch, keeping nested or overlapping events intact."""

import argparse
import gzip
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from align_tp import GPU, PROJECTION


def phases(events):
    launches = {}
    device = defaultdict(list)
    for e in events:
        corr = e.get("args", {}).get("correlation")
        if corr is None or e.get("ph") != "X":
            continue
        if e.get("cat") == "cuda_runtime" and e["name"] == "hipGraphLaunch":
            if corr in launches:
                raise ValueError("Repeated graph launch ID")
            launches[corr] = e["ts"]
        elif e.get("cat") in GPU:
            device[corr].append(e)
    records = []
    for corr in sorted(launches, key=launches.get):
        rows = device[corr]
        if not rows:
            raise ValueError("Missing correlated GPU events")
        first = min(e["ts"] for e in rows)
        end = max(e["ts"] + e["dur"] for e in rows)
        count = sum(e["cat"] == "kernel" and PROJECTION in e["name"] for e in rows)
        records.append(
            {
                "correlation": corr,
                "projections": count,
                "events": len(rows),
                "start_us": first,
                "span_ms": (end - first) / 1000,
            }
        )
    if (
        len(records) < 4
        or len(records) % 2
        or any(
            e["projections"] != (41 if i % 2 == 0 else 0) for i, e in enumerate(records)
        )
    ):
        raise ValueError(
            f"Not a full TP4 target/draft sample: {[r['projections'] for r in records]}"
        )
    target = records[::2]
    draft = records[1::2]
    cycles = [
        (b["start_us"] - a["start_us"]) / 1000 for a, b in itertools.pairwise(target)
    ]
    if any(a["start_us"] >= b["start_us"] for a, b in itertools.pairwise(records)):
        raise ValueError("Interleaved GPU launches")
    return {
        "target_ms": statistics.mean(x["span_ms"] for x in target),
        "draft_ms": statistics.mean(x["span_ms"] for x in draft),
        "cycle_ms": statistics.mean(cycles),
        "cycles": cycles,
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = {}
    for p in sorted(args.directory.glob("*.pt.trace.json.gz")):
        with gzip.open(p, "rt") as f:
            results[p.name] = phases(json.load(f)["traceEvents"])
    if len(results) != 4:
        raise ValueError("Expected all four TP ranks")
    print(json.dumps(results, indent=2))
