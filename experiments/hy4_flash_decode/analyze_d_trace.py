# SPDX-License-Identifier: Apache-2.0
"""Cross-rank D trace summary. Keep diagnostic kernels and timing results separate."""

import argparse
import gzip
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BINS = {
    "projection_bss": "BSS_BH_MT128x128x32",
    "deep_ep_dispatch": "deep_ep::internode_ll::dispatch<",
    "deep_ep_combine": "deep_ep::internode_ll::combine<",
    "grouped_int8": "DEEPGEMM_W4A8_I8_PERC",
    "sparse_mla": "flash_fwd_fixed_splitkv_mla_fp8_sparse",
    "int8_quant": "dynamic_scaled_int8_quant_kernel",
}


def merge(items):
    result = []
    for a, b in sorted(items):
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def summarize(events):
    times = []
    recv = []
    steps = set()
    totals = defaultdict(float)
    calls = defaultdict(int)
    for event in events:
        if event.get("dur", 0) <= 0:
            continue
        ts = event["ts"]
        dur = event["dur"]
        name = event["name"]
        cat = event.get("cat")
        if name == "gloo:recv":
            recv.append((ts, ts + dur))
        if cat == "user_annotation" and name.startswith("execute_context_"):
            steps.add((ts, dur, name))
        if cat not in {"kernel", "gpu_memcpy", "gpu_memset"}:
            continue
        times.append((ts, ts + dur))
        for group, marker in BINS.items():
            if marker in name:
                totals[group] += dur
                calls[group] += 1
                break
    intervals = merge(times)
    if not intervals:
        raise ValueError("No GPU events")
    waits = merge(recv)
    holes = [
        (left[1], right[0])
        for left, right in itertools.pairwise(intervals)
        if right[0] - left[1] > 2000
    ]
    return {
        "step_annotations": len(steps),
        "contexts": [s[2] for s in sorted(steps)],
        "gpu_span_ms": (intervals[-1][1] - intervals[0][0]) / 1000,
        "busy_union_ms": sum(b - a for a, b in intervals) / 1000,
        "gaps_over_2ms": sum(b - a for a, b in holes) / 1000,
        "gap_gloo_overlap_ms": sum(
            max(0, min(b, d) - max(a, c)) for a, b in holes for c, d in waits
        )
        / 1000,
        "calls": dict(calls),
        "sum_ms": {k: v / 1000 for k, v in totals.items()},
    }


def hotspots(events, top):
    kernels = Counter()
    counts = Counter()
    intervals = defaultdict(list)
    for e in events:
        if (
            e.get("cat") not in {"kernel", "gpu_memcpy", "gpu_memset"}
            or e.get("dur", 0) <= 0
        ):
            continue
        key = e["name"]
        counts[key] += 1
        kernels[key] += e["dur"]
        intervals[e.get("args", {}).get("stream", e.get("tid", "unknown"))].append(
            (e["ts"], e["ts"] + e["dur"])
        )
    return {
        "busy_by_stream_ms": {
            str(i): sum(b - a for a, b in merge(v)) / 1000 for i, v in intervals.items()
        },
        "top_by_total": [
            {
                "name": key,
                "calls": counts[key],
                "total_ms": total / 1000,
                "mean_us": total / counts[key],
            }
            for key, total in kernels.most_common(top)
        ],
    }


def run(folder, expected, tp=1, top=0):
    if min(tp, expected) < 1 or top < 0:
        raise ValueError("Check degree and kernel count")
    ranks = {}
    for path in sorted(folder.rglob("*.pt.trace.json.gz")):
        m = re.search(r"_dp(\d+)_pp0_tp(\d+)_dcp0_", path.name)
        if not m:
            raise ValueError("Expected a single PP/DCP stage and explicit DP/TP ranks")
        dp_rank, tp_rank = map(int, m.groups())
        flat = dp_rank * tp + tp_rank
        if dp_rank >= expected or tp_rank >= tp or flat in ranks:
            raise ValueError("Out-of-range or duplicate DP/TP rank")
        with gzip.open(path) as f:
            events = json.load(f)["traceEvents"]
        ranks[flat] = summarize(events)
        if top:
            ranks[flat].update(hotspots(events, top))
        if tp != 1:
            ranks[flat].update(dp=dp_rank, tp=tp_rank)
    if set(ranks) != set(range(expected * tp)):
        raise ValueError("Missing rank trace")
    return ranks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dp", type=int, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.folder, args.dp, args.tp, args.top), indent=2, sort_keys=True
        )
    )
