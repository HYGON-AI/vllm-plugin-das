# SPDX-License-Identifier: Apache-2.0
"""Describe TP4 graph intervals without adding overlapped ranks or crossing streams."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from decode_marks import LAYERS


def groups(rows):
    samples = defaultdict(dict)
    for item in rows:
        layer, rank = item["layer"], item["rank"]
        value = item["median_us"]
        if (
            rank not in range(4)
            or layer not in LAYERS
            or not math.isfinite(value)
            or not 0 <= item["min_us"] <= value <= item["max_us"]
        ):
            raise ValueError("Invalid event sample")
        key = ("DSA" if layer % 4 == 1 else "SWA", item["start"], item["end"])
        if (rank, layer) in samples[key]:
            raise ValueError("Duplicate interval")
        samples[key][rank, layer] = value
    result = []
    for (kind, start, end), values in sorted(samples.items()):
        layers = sorted({l for r, l in values})
        if len(values) != 4 * len(layers):
            raise ValueError("Incomplete TP4 interval")
        per_rank = [statistics.median(values[r, l] for l in layers) for r in range(4)]
        result.append(
            dict(
                kind=kind,
                start=start,
                end=end,
                layers=" ".join(map(str, layers)),
                median_us=statistics.median(per_rank),
                **{f"rank{r}_us": v for r, v in enumerate(per_rank)},
            )
        )
    if not result:
        raise ValueError("No event intervals")
    return sorted(result, key=lambda row: -row["median_us"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = json.loads(args.summary.read_text())
    if data["scope"] != "diagnostic only":
        p.error("Need run_marks output")
    rows = groups(data["intervals"])
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
