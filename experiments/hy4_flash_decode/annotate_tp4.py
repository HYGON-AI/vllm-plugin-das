# SPDX-License-Identifier: Apache-2.0
"""Align raw GPU events and annotate the pinned TP4 verification graph by ordinal."""

import argparse
import csv
import gzip
import json
import re
from pathlib import Path

from align_tp import GPU
from graph_phases import phases


def source_sequence(graph):
    sequence = []
    for line in graph.splitlines():
        if "= torch.ops.vllm.all_reduce(" not in line or line.strip().startswith("#"):
            continue
        match = re.search(r"bf16\[\w+, (\d+)\].*all_reduce\((\w+),", line)
        if not match:
            raise ValueError("Unexpected collective")
        width, name = match.groups()
        sequence.append((int(width), re.sub(r"_\d+$", "", name)))
    return sequence


def classify(index, signature):
    expected = [
        ("embedding", 3072, "Embedding"),
        ("rocm_unquantized_gemm", 3072, "Attention output"),
        ("int8_scaled_mm_func", 3072, "Dense FFN"),
    ]
    for layer in range(1, 42):
        if layer in (1, 11, 21, 31):
            expected += [("linear", 3072, "Engram")] * 5
        expected += [
            ("int8_scaled_mm_func", 3072, "Attention output"),
            ("moe_forward", 1536, "MoE routed"),
            ("int8_scaled_mm_func", 3072, "MoE shared"),
        ]
    if len(signature) != 146 or any(
        (n, op) != actual
        for (op, n, _), actual in zip(expected, signature, strict=True)
    ):
        raise ValueError("Expected the original TP4 backbone with separate reductions")
    return expected[index][2]


def check_draft_count(observed, prior):
    # This DFly3 build exposes 5 draft collectives with the default HIP
    # profiler filter and 20 with HIP_GRAPH_ACCUMULATE_DISPATCH=0.
    if observed not in (5, 20) or (prior is not None and observed != prior):
        raise ValueError("Inconsistent draft collective coverage")
    return observed


def export(files, signature, out):
    if len(files) != 4:
        raise ValueError("Need four trace files in TP rank order")
    roles = [classify(j, signature) for j in range(146)]
    matrix = []
    slices = []
    draft_count = None
    origin = None
    for rank, file in enumerate(files):
        with gzip.open(file, "rt") as f:
            events = json.load(f)["traceEvents"]
        records = phases(events)["records"]
        gpu = sorted(
            (e for e in events if e.get("cat") in GPU and e.get("ph") == "X"),
            key=lambda e: e["ts"],
        )
        if origin is None:
            origin = min(e["ts"] for e in events if "ts" in e and e["ts"] > 0)
        launches = []
        for j, rec in enumerate(records):
            ar = [
                e
                for e in gpu
                if e["args"].get("correlation") == rec["correlation"]
                and e["name"].startswith("ncclDevKernel")
            ]
            if j % 2:
                draft_count = check_draft_count(len(ar), draft_count)
                continue
            if len(ar) != 146:
                raise ValueError("Unexpected number of backbone collectives")
            launches.append(ar)
        matrix.append(launches)
        pid = rank + 1
        slices.append(
            {
                "ph": "M",
                "pid": pid,
                "tid": 0,
                "name": "process_name",
                "args": {"name": f"TP4 rank {rank}"},
            }
        )

        def track(tid, name, pid=pid):
            slices.append(
                {
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "name": "thread_name",
                    "args": {"name": name},
                }
            )

        track(1, "Inferred AllReduce order (duplicate)")
        streams = sorted({e["args"]["stream"] for e in gpu})
        tids = {s: i + 2 for i, s in enumerate(streams)}
        for s, tid in tids.items():
            track(tid, f"Stream {s}")
        numbers = {
            id(e): (n, j) for n, ar in enumerate(launches) for j, e in enumerate(ar)
        }
        for e in gpu:
            if e["dur"] <= 0:
                continue
            a = e["args"]
            ts = round(e["ts"] - origin, 3)
            q = {
                "ph": "X",
                "pid": pid,
                "tid": tids[a["stream"]],
                "ts": ts,
                "dur": e["dur"],
                "name": e["name"],
                "cat": e["cat"],
                "args": {
                    "stream": a["stream"],
                    "correlation": a.get("correlation"),
                    "relative_start_us": ts,
                },
            }
            slices.append(q)
            if id(e) in numbers:
                n, j = numbers[id(e)]
                slices.append(
                    dict(
                        q,
                        tid=1,
                        cat="inferred",
                        name=f"#{j + 1} {roles[j]}",
                        args=dict(
                            q["args"],
                            main_graph=n + 1,
                            source=signature[j][1],
                            BF16_width=signature[j][0],
                        ),
                    )
                )
    rows = []
    for n, group in enumerate(zip(*matrix, strict=True)):
        for j, ops in enumerate(zip(*group, strict=True)):
            starts = [e["ts"] - origin for e in ops]
            ends = [s + e["dur"] for s, e in zip(starts, ops, strict=True)]
            if min(ends) <= max(starts):
                raise ValueError("No common interval, check alignment")
            rows.append(
                [
                    n + 1,
                    j + 1,
                    roles[j],
                    *signature[j],
                    *[round(x, 3) for x in starts],
                    *[e["dur"] for e in ops],
                    round(max(starts) - min(starts), 3),
                    round(max(starts) - starts[0], 3),
                    round(min(ends) - max(starts), 3),
                    round(max(ends) - min(ends), 3),
                ]
            )
    with out.with_suffix(".csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "graph",
                "ordinal_1based",
                "inferred_by_order",
                "BF16_width",
                "input_node",
                *[f"rank{r}_start_us" for r in range(4)],
                *[f"rank{r}_duration_us" for r in range(4)],
                "entry_spread_us",
                "rank0_before_last_start_us",
                "common_interval_us",
                "exit_spread_us",
            ]
        )
        w.writerows(rows)
    slices.append(
        {"name": "Trace origin", "pid": 1, "tid": 1, "ph": "i", "s": "t", "ts": 0}
    )
    with gzip.open(out.with_suffix(".pt.trace.json.gz"), "xt") as f:
        json.dump({"traceEvents": slices}, f, separators=(",", ":"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--graphs", type=Path, nargs=4, required=True)
    p.add_argument("--traces", type=Path, nargs=4, required=True)
    a = p.parse_args()
    sources = [source_sequence(f.read_text()) for f in a.graphs]
    if not all(s == sources[0] for s in sources):
        raise ValueError("Unequal rank graphs")
    export(a.traces, sources[0], a.out)
