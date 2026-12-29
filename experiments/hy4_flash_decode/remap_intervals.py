# SPDX-License-Identifier: Apache-2.0
"""Compare same-anchor layer intervals for the 42-layer TP4 graph sample."""

import argparse
import gzip
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from align_tp import GPU
from graph_phases import phases

DSA = {0, 1, *range(5, 42, 4)}


def intervals(rows, corr):
    ev = sorted(rows, key=lambda e: e["ts"])
    remap = [
        i for i, e in enumerate(ev) if e["name"] == "sparse_mla_index_remap_kernel"
    ]
    if len(remap) != 42:
        raise ValueError("Missing or extra remap anchors")
    raw = []
    for layer, (a, b) in enumerate(itertools.pairwise(remap), 1):
        between = ev[a:b]
        dsa = sum(e["name"] == "_expand_groups" for e in between)
        if dsa != int(layer in DSA):
            raise ValueError(f"Unexpected expansion count at layer {layer}")
        nccl = sum(e["dur"] for e in between if "ncclDevKernel" in e["name"])
        span = ev[b]["ts"] - ev[a]["ts"]
        raw.append(
            {
                "corr": corr,
                "next_layer": layer,
                "prev": "ds" if layer - 1 in DSA else "sw",
                "nxt": "ds" if dsa else "sw",
                "span_us": span,
                "nccl_sum_us": nccl,
            }
        )
    return raw


def report(events):
    groups = defaultdict(list)
    meta = phases(events)
    ids = [e["correlation"] for e in meta["records"] if e["projections"] == 41]
    for e in events:
        if e.get("cat") in GPU and e.get("args", {}).get("correlation") in ids:
            groups[e["args"]["correlation"]].append(e)
    raw = [r for corr in ids for r in intervals(groups[corr], corr)]
    stats = {}
    for prev in ("ds", "sw"):
        for nxt in ("ds", "sw"):
            items = [r for r in raw if r["nxt"] == nxt and r["prev"] == prev]
            stats[prev + nxt] = {
                "count": len(items),
                "mean_us": statistics.mean(x["span_us"] for x in items),
                "median_us": statistics.median(x["span_us"] for x in items),
                "nccl_us": statistics.mean(x["nccl_sum_us"] for x in items),
            }
    return {"stats": stats, "rows": raw}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = {}
    for p in sorted(args.directory.glob("*.pt.trace.json.gz")):
        with gzip.open(p, "rt") as f:
            results[p.name] = report(json.load(f)["traceEvents"])
    if len(results) != 4:
        raise ValueError("Expected all four TP ranks")
    print(json.dumps(results, indent=2))
