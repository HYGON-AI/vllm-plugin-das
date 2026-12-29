# SPDX-License-Identifier: Apache-2.0
"""Require a consistent N384 replay improvement across independent runs."""

import argparse
import json
import math
import statistics
from pathlib import Path

from replay_moe import PAIRS


def compare(rows):
    first = rows[0]
    if len(rows) < 2 or any(
        any(r[k] != first[k] for k in ("rows", "lookup", "baseline")) for r in rows
    ):
        raise ValueError("Unpaired measurement")
    base = first["baseline"]
    if base not in PAIRS:
        raise ValueError("Bad control")
    summaries = []
    for r in rows:
        sample = r["measurements"]
        if set(sample) != set(PAIRS):
            raise ValueError("Incomplete replay")
        times = {}
        for k, v in sample.items():
            x = v["rounds_us"]
            if len(x) != 9 or not all(t > 0 and math.isfinite(t) for t in x):
                raise ValueError("Timing error")
            if not v["ref"]["finite"] or not 0 <= v["ref"]["nrmse"] <= 0.03:
                raise ValueError("Invalid reference result")
            times[k] = statistics.median(x)
        summaries.append(times)
    eligible = {}
    for pair in PAIRS:
        if not all(r["measurements"][pair]["exact"] for r in rows):
            continue
        eligible[pair] = min(1 - t[pair] / t[base] for t in summaries)
    best = max(eligible, key=eligible.get, default=None)
    return {
        "rows": first["rows"],
        "lookup": first["lookup"],
        "baseline": base,
        "median_us": summaries,
        "minimum_reduction": eligible,
        "candidate": best if best and eligible[best] > 0 else None,
    }


def read(folders):
    if len({f.resolve(strict=True) for f in folders}) != len(folders):
        raise ValueError("Repeated input")
    results = []
    for folder in folders:
        data = {}
        for path in folder.glob("m*.json"):
            row = json.loads(path.read_text())
            if path.name != f"m{row['rows']}.json":
                raise ValueError("Bad shape filename")
            data[row["rows"]] = row
        if not data or (results and results[0].keys() != data.keys()):
            raise ValueError("Missing measurements")
        results.append(data)
    return [compare([r[m] for r in results]) for m in sorted(results[0])]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    print(json.dumps(read(p.parse_args().folders), indent=2, allow_nan=False))
