# SPDX-License-Identifier: Apache-2.0
"""Compare the same complete local EP steps across asynchronous profiler windows."""

import argparse
import gzip
import itertools
import json
import re
import statistics
from pathlib import Path

from analyze_d_trace import BINS, merge, summarize


def match(starts, layers):
    # Each trace starts/stops on a graph boundary. A dummy worker can capture
    # more graphs than a worker whose counters advance at every live step.
    if (
        layers < 1
        or not starts
        or any(
            not v or len(v) % layers or any(a >= b for a, b in itertools.pairwise(v))
            for v in starts.values()
        )
    ):
        raise ValueError("Need complete ordered EP steps")
    first = {r: v[::layers] for r, v in starts.items()}
    base = min(first, key=lambda r: len(first[r]))
    ref = first[base]
    if len(ref) < 2:
        raise ValueError("Need at least two complete steps")
    period = min(b - a for a, b in itertools.pairwise(ref))
    matches = []
    for ts in ref:
        found = {}
        for r, v in first.items():
            close = [i for i, x in enumerate(v) if abs(x - ts) < period / 4]
            if len(close) != 1:
                break
            found[r] = close[0]
        if len(found) == len(first):
            matches.append(found)
    if len(matches) < 2 or any(
        b[r] != a[r] + 1 for a, b in itertools.pairwise(matches) for r in starts
    ):
        raise ValueError("No unambiguous contiguous common steps")
    return matches


def global_gaps(data, lo, hi):
    # All cards are on the same host. Exclude edges without recorded work
    # on both sides. A hole on a single rank can be hidden by work elsewhere.
    busy = merge(
        (max(e["ts"], lo), min(e["ts"] + e["dur"], hi))
        for events in data.values()
        for e in events
        if e["cat"] in {"kernel", "gpu_memcpy", "gpu_memset"}
        and lo < e["ts"] + e["dur"]
        and hi > e["ts"]
    )
    if hi <= lo or not busy:
        raise ValueError("Empty trace intersection")
    holes = [b[0] - a[1] for a, b in itertools.pairwise(busy) if b[0] - a[1] > 2000]
    return {
        "over_2ms_count": len(holes),
        "over_2ms_sum_ms": sum(holes) / 1000,
        "longest_over_2ms_ms": max(holes, default=0) / 1000,
    }


def analyze(folder, dp, layers):
    ranks = {}
    for f in folder.rglob("*.pt.trace.json.gz"):
        m = re.search(r"_dp(\d+)_pp0_tp0_", f.name)
        if not m or int(m[1]) in ranks:
            raise ValueError("Use a single TP1 capture")
        ranks[int(m[1])] = f
    if set(ranks) != set(range(dp)):
        raise ValueError("Missing ranks")
    data = {}
    epochs = set()
    for r, f in ranks.items():
        with gzip.open(f) as fh:
            t = json.load(fh)
        epochs.add(t["baseTimeNanoseconds"])
        data[r] = [
            {"ts": e["ts"], "name": e["name"], "cat": e["cat"], "dur": e["dur"]}
            for e in t["traceEvents"]
            if e.get("dur", 0) > 0
            and (
                e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                or e["name"] == "gloo:recv"
            )
        ]
    if len(epochs) != 1:
        raise ValueError("Different profiler time bases")

    def series(k):
        return {
            r: sorted(
                e["ts"] for e in v if e["cat"] == "kernel" and BINS[k] in e["name"]
            )
            for r, v in data.items()
        }

    disp = series("deep_ep_dispatch")
    comb = series("deep_ep_combine")
    for r, seq in disp.items():
        if (
            len(seq) != len(comb[r])
            or not all(a < b for a, b in zip(seq, comb[r]))
            or not all(a < b for a, b in zip(comb[r], seq[1:]))
        ):
            raise ValueError(f"Unexpected dispatch/combine order on rank {r}")
    aligned = match(disp, layers)
    out = {}
    for r, events in data.items():
        lo = disp[r][aligned[0][r] * layers]
        hi = disp[r][aligned[-1][r] * layers]
        selected = []
        for e in events:
            a = max(e["ts"], lo)
            b = min(e["ts"] + e["dur"], hi)
            if b > a:
                selected.append({**e, "ts": a, "dur": b - a})
        stats = summarize(selected)
        del stats["step_annotations"]
        for k in ("deep_ep_dispatch", "deep_ep_combine"):
            if stats["calls"][k] != layers * (len(aligned) - 1):
                raise ValueError("Unexpected EP count in common window")
        stats.update(first_step=aligned[0][r], window_ms=(hi - lo) / 1000)
        out[r] = stats
    skew = {}
    for k, s in [("dispatch", disp), ("combine", comb)]:
        spread = []
        for step in aligned[:-1]:
            for layer in range(layers):
                starts = [s[r][step[r] * layers + layer] for r in ranks]
                spread.append(max(starts) - min(starts))
        skew[k] = {
            "median_us": statistics.median(spread),
            "max_us": max(spread),
            "first_layer_median_us": statistics.median(spread[::layers]),
        }
    common = global_gaps(
        data,
        max(disp[r][aligned[0][r] * layers] for r in ranks),
        min(disp[r][aligned[-1][r] * layers] for r in ranks),
    )
    return {
        "global_idle": common,
        "steps": len(aligned) - 1,
        "launch_spread": skew,
        "by_rank": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--dp", type=int, required=True)
    p.add_argument("--layers", type=int, default=41)
    args = p.parse_args()
    print(
        json.dumps(analyze(args.folder, args.dp, args.layers), indent=2, sort_keys=True)
    )
