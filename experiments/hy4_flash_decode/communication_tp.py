# SPDX-License-Identifier: Apache-2.0
"""Compare RCCL device intervals in the pinned four-way DFly3 target trace."""

import argparse
import gzip
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from graph_phases import phases


def classify(kernel):
    for prefix, name in [
        ("triton_red_fused_rms_norm_1", "before_rms"),
        ("Cijk_Alik_Bljk_BBH_MT64x32x128", "before_bbh"),
        ("triton_red_fused_add_rms_norm_5", "before_add_rms"),
    ]:
        if kernel.startswith(prefix):
            return name
    return "other"


def align(rows):
    if len(rows) != 4 or len({x[0] for x in rows}) != 1:
        raise ValueError("Need one matching collective on four ranks")
    starts = [r[1] for r in rows]
    ends = [r[2] for r in rows]
    if not all(
        math.isfinite(a) and math.isfinite(b) and b > a
        for a, b in zip(starts, ends, strict=True)
    ):
        raise ValueError("Invalid event")
    if min(ends) <= max(starts):
        raise ValueError("No common device interval, check clocks and pairing")
    return {
        "name": rows[0][0],
        "start_spread": max(starts) - min(starts),
        "end_spread": max(ends) - min(ends),
        "common": min(ends) - max(starts),
        "start_to_last_mean": max(starts) - statistics.mean(starts),
        "duration_mean": statistics.mean(
            b - a for a, b in zip(starts, ends, strict=True)
        ),
        "last_rank": starts.index(max(starts)),
    }


def rank_events(events):
    targets = [r for r in phases(events)["records"] if r["projections"] == 41]
    result = []
    for record in targets:
        corr = record["correlation"]
        kernels = sorted(
            [
                e
                for e in events
                if e.get("cat") == "kernel"
                and e.get("ph") == "X"
                and e.get("args", {}).get("correlation") == corr
            ],
            key=lambda e: e["ts"],
        )
        comm = [e for e in kernels if e["name"].startswith("ncclDevKernel")]
        if len({e["args"]["stream"] for e in comm}) != 1:
            raise ValueError("Expected single communication stream")
        seq = [e for e in kernels if e["args"]["stream"] == comm[0]["args"]["stream"]]
        rows = [
            (classify(seq[i + 1]["name"]), e["ts"], e["ts"] + e["dur"])
            for i, e in enumerate(seq)
            if e["name"].startswith("ncclDevKernel")
        ]
        if Counter(r[0] for r in rows) != {
            "before_rms": 42,
            "before_add_rms": 38,
            "before_bbh": 41,
            "other": 25,
        }:
            raise ValueError("Unexpected TP4 dispatch signature")
        result.append(rows)
    return result


def analyze(root):
    ranks = {}
    bases = set()
    for path in root.glob("*.pt.trace.json.gz"):
        match = re.search(r"_rank([0-9]+)\.", path.name)
        if not match:
            continue
        rank = int(match[1])
        if rank in ranks:
            raise ValueError("Duplicate rank")
        with gzip.open(path) as f:
            trace = json.load(f)
        bases.add(trace["baseTimeNanoseconds"])
        ranks[rank] = rank_events(trace["traceEvents"])
    if len(bases) != 1 or set(ranks) != set(range(4)):
        raise ValueError("Need a four-rank capture on the same time base")
    data = defaultdict(list)
    steps = 0
    for cycle in zip(*(ranks[r] for r in range(4)), strict=True):
        steps += 1
        for rows in zip(*cycle, strict=True):
            r = align(rows)
            data[r["name"]].append(r)
    if steps < 4:
        raise ValueError("Insufficient steps")
    groups = {}
    for name, records in data.items():
        groups[name] = {
            "n": len(records),
            "last_rank_counts": dict(Counter(r["last_rank"] for r in records)),
        }
        for key in (
            "duration_mean",
            "start_spread",
            "end_spread",
            "start_to_last_mean",
            "common",
        ):
            v = [r[key] for r in records]
            groups[name][key] = {
                "median_us": statistics.median(v),
                "sum_per_step_us": sum(v) / steps,
            }
    return {
        "steps": steps,
        "groups": groups,
        "scope": "Device interval overlap, not bandwidth or removable wait. Label = next visible kernel on stream.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
