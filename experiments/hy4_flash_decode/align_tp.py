# SPDX-License-Identifier: Apache-2.0
"""Bracket TP4 decode cycles by the stable routing or a qualified projection kernel."""

import argparse
import gzip
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from align_ep import global_gaps, match
from analyze_d_trace import hotspots, summarize

GATE = "_flash_sigmoid_gate"
GPU = {"kernel", "gpu_memcpy", "gpu_memset"}


def group(name):
    n = name.lower()
    for label, choices in (
        (
            "collectives",
            (
                "nccldevkernel",
                "allreduce",
                "all_reduce",
                "allgather",
                "all_gather",
                "reducescatter",
            ),
        ),
        ("gate", (GATE,)),
        ("expert", ("w4a8", "moe", "fmoe")),
        ("ihc", ("_ihc_",)),
        ("attention", ("flash_fwd", "mla_fp8", "mla_decode", "mla_sparse")),
        ("index", ("topk", "mqa_logits", "indexer")),
        ("matmul", ("cijk_", "gemm")),
        ("copy", ("memcpy", "memset")),
    ):
        if any(v in n for v in choices):
            return label
    return "other"


def overlap(events):
    """Partition GPU busy time without charging simultaneous families twice."""
    changes = Counter()
    for e in events:
        if e["cat"] not in GPU:
            continue
        key = group(e["name"])
        changes[e["ts"], key] += 1
        changes[e["ts"] + e["dur"], key] -= 1
    active = Counter()
    durations = Counter()
    prev = None
    for (now, key), delta in sorted(changes.items()):
        if prev is not None and active and now > prev:
            durations[next(iter(active)) if len(active) == 1 else "overlap"] += (
                now - prev
            ) / 1000
        active[key] += delta
        if not active[key]:
            del active[key]
        prev = now
    return dict(durations)


PROJECTION = (
    "Cijk_Alik_Bljk_I8BS_MT16x16x64_TT2_2_WG8_8_1_MFWGS64_WGM1_bias_channelwise"
)


def cycles(data, layers=41, marker=GATE):
    gate = {
        r: sorted(
            e["ts"] for e in events if e["cat"] == "kernel" and marker in e["name"]
        )
        for r, events in data.items()
    }
    aligned = match(gate, layers)
    steps = len(aligned) - 1
    stats = {}
    bounds = []
    for r, events in data.items():
        start, stop = (gate[r][m[r] * layers] for m in (aligned[0], aligned[-1]))
        bounds.append((start, stop))
        clipped = []
        for e in events:
            lo = max(start, e["ts"])
            hi = min(stop, e["ts"] + e["dur"])
            if hi > lo:
                clipped.append({**e, "ts": lo, "dur": hi - lo})
        breakdown = overlap(clipped)
        gpu = summarize(clipped)
        if abs(sum(breakdown.values()) - gpu["busy_union_ms"]) > 1e-4:
            raise ValueError("Duration mismatch")
        stats[r] = {
            "first_cycle": aligned[0][r],
            "cycle_ms": (stop - start) / 1000 / steps,
            "unattributed_ms_per_cycle": ((stop - start) / 1000 - gpu["busy_union_ms"])
            / steps,
            "exclusive_family_ms_per_cycle": {
                k: v / steps for k, v in breakdown.items()
            },
            "raw_window": hotspots(clipped, 40),
        }
    spread = []
    for step in aligned[:-1]:
        for layer in range(layers):
            times = [gate[r][step[r] * layers + layer] for r in gate]
            spread.append(max(times) - min(times))
    return {
        "cycles": steps,
        "ranks": stats,
        "marker": marker,
        "marker_start_skew_median_us": statistics.median(spread),
        "global_trace_gaps": global_gaps(
            data, max(a for a, b in bounds), min(b for a, b in bounds)
        ),
    }


def analyze(folder, projection=False):
    data = {}
    epochs = set()
    for f in folder.rglob("*.pt.trace.json.gz"):
        m = re.search(r"_dp0_pp0_tp([0-3])_dcp0_", f.name)
        if not m or int(m[1]) in data:
            raise ValueError("Expected exactly one TP4 capture")
        with gzip.open(f) as fh:
            t = json.load(fh)
        epochs.add(t["baseTimeNanoseconds"])
        data[int(m[1])] = [
            e for e in t["traceEvents"] if e.get("dur", 0) > 0 and e.get("cat") in GPU
        ]
    if set(data) != set(range(4)) or len(epochs) != 1:
        raise ValueError("Incomplete ranks or inconsistent epochs")
    if projection:
        for events in data.values():
            if (
                sum(e["cat"] == "kernel" and PROJECTION in e["name"] for e in events)
                != 5 * 41
            ):
                raise ValueError("Expected five steps of 41 matching projections")
        return cycles(data, marker=PROJECTION)
    return cycles(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--projection", action="store_true")
    a = parser.parse_args()
    print(json.dumps(analyze(a.folder, a.projection), indent=2, sort_keys=True))
