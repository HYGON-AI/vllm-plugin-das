# SPDX-License-Identifier: Apache-2.0
"""Cross-check HY4 Flash EP8 projection sites and the observed step kernels.
FX targets and GPU kernel families are separate evidence. No attribution by name alone.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from analyze_d_trace import merge

PARAM = re.compile(
    r'\b([a-zA-Z0-9_]+modules_layers_modules_\d+_modules_[a-zA-Z0-9_]+?_parameters_weight_): "i8\[(\d+), (\d+)\]"',
    re.IGNORECASE,
)
CALL = re.compile(
    r" = torch\.ops\.vllm\.int8_scaled_mm_func(?:\.default)?\([^,]+, ([a-zA-Z0-9_]+),"
)
NAME = re.compile(
    r"_modules_layers_modules_(\d+)_modules_.*?_modules_([a-z0-9_]+)_parameters_weight_$"
)
STEP = re.compile(r"execute_context_0\(0\)_generation_(\d+)\((\d+)\)$")
STAGES = {
    "mls": ("w4a8_mls_decode", "w4a8_mls_fused", "mega_moe_decode_w4a8", "hy41_ep8"),
    "int8_gemm": ("_I8BS_", "_I8SS_", "_I8BB_"),
    "triton_scaled_mm": ("scaled_mm_kernel",),
    "bf16_gemm": ("_BBH_", "_BSS_", "_BBSS_", "_BBS_"),
    "fp32_gemm": ("_SB_",),
    "collective": ("ncclDevKernel", "ncclKernel", "rcclDevKernel", "custom_all_reduce"),
    "flash": (
        "flash_fwd_fixed_splitkv_mla",
        "sparse_attn_fwd_kernel",
        "hy4_mls_resident_heads",
    ),
    "int8_input": ("dynamic_scaled_int8_quant_kernel",),
    "ihc": ("_ihc_",),
    "router": ("_flash_sigmoid_gate",),
    "index": (
        "paged_mqa_",
        "indexpool_",
        "adaptive_topk_kernel",
        "sparse_mla_index_remap",
        "_ep8_slots",
    ),
}


def projection_sites(code):
    weights = {}
    for name, k, n in PARAM.findall(code):
        key = name.lower()
        shape = int(k), int(n)
        if weights.setdefault(key, shape) != shape:
            raise ValueError("Inconsistent weight annotation")
    seen = set()
    summary = Counter()
    for name in CALL.findall(code):
        key = name.lower()
        match = NAME.search(key)
        if not match or key not in weights or key in seen:
            raise ValueError(f"Unknown or repeated weight {name}")
        seen.add(key)
        role = match.group(2).replace("_modules_", ".")
        k, n = weights[key]
        summary[(role, k, n)] += 1
    if not summary:
        raise ValueError("No quantized projection sites")
    return [
        {"op": role, "k": k, "n": n, "calls": c}
        for (role, k, n), c in sorted(summary.items())
    ]


def check_graphs(folder):
    records = {}
    for p in sorted(folder.glob("rank_*/backbone/computation_graph.py")):
        r = re.fullmatch(r"rank_0_([0-7])", p.parent.parent.name)
        if not r:
            raise ValueError("Unexpected graph rank")
        records[int(r[1])] = projection_sites(p.read_text())
    if set(records) != set(range(8)):
        raise ValueError("Expected eight backbone graphs")
    if not all(row == records[0] for row in records.values()):
        raise ValueError("Projection sites differ by rank")
    sites = records[0]
    return {
        "ranks": len(records),
        "int8_sites": sum(x["calls"] for x in sites),
        "sites": sites,
    }


def kernel_group(name):
    for g, words in STAGES.items():
        if any(w in name for w in words):
            return g
    return "other"


def windows(events):
    streams = defaultdict(list)
    kernels = []
    for x in events:
        d = x.get("dur", 0)
        if d <= 0:
            continue
        category = x.get("cat")
        if category == "gpu_user_annotation":
            parsed = STEP.fullmatch(x["name"])
            if parsed and int(parsed[1]) > 0:
                streams[(x["pid"], x["tid"])].append(
                    (x["ts"], x["ts"] + d, int(parsed[1]), int(parsed[2]))
                )
        elif category in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(x)
    if not streams:
        raise ValueError("Need GPU decode annotations")

    # GPU annotations appear on multiple streams. Pick the stream with the
    # largest covered duration. Count each device event within its window once.
    def span(key):
        return sum(b - a for a, b, _, _ in streams[key])

    primary = max(streams, key=span)
    prev = None
    steps = []
    for a, b, c, rows in sorted(streams[primary]):
        if prev is not None and a < prev:
            raise ValueError("Overlapping annotations on primary stream")
        prev = b
        spans = []
        counts = Counter()
        elapsed = Counter()
        for x in kernels:
            if x["pid"] != primary[0]:
                continue
            start = max(a, x["ts"])
            stop = min(b, x["ts"] + x["dur"])
            if start >= stop:
                continue
            duration = stop - start
            key = kernel_group(x["name"]) if x["cat"] == "kernel" else "copy_fill"
            spans.append((start, stop))
            counts[key] += 1
            elapsed[key] += duration / 1000
        if not spans:
            raise ValueError("Empty device annotation")
        busy = sum(y - x for x, y in merge(spans))
        steps.append(
            {
                "concurrency": c,
                "rows": rows,
                "step_ms": (b - a) / 1000,
                "idle_ms": max(0.0, b - a - busy) / 1000,
                "counts": dict(counts),
                "gpu_activity_ms": dict(elapsed),
            }
        )
    return steps


def grouped(steps):
    groups = defaultdict(list)
    for step in steps:
        groups[(step["concurrency"], step["rows"])].append(step)
    out = []
    for (c, rows), items in sorted(groups.items()):
        categories = sorted(set().union(*(x["counts"] for x in items)))
        agg = {}
        for group in categories:
            calls = [x["counts"].get(group, 0) for x in items]
            agg[group] = {
                "min_calls": min(calls),
                "median_calls": median(calls),
                "max_calls": max(calls),
                "median_ms": median(x["gpu_activity_ms"].get(group, 0) for x in items),
            }
        out.append(
            {
                "concurrency": c,
                "rows": rows,
                "samples": len(items),
                "median_step_ms": median(x["step_ms"] for x in items),
                "median_idle_ms": median(x["idle_ms"] for x in items),
                "activity": agg,
            }
        )
    return out


def read_traces(folder):
    ranks = {}
    for path in sorted(folder.rglob("*.pt.trace.json.gz")):
        m = re.search(r"_dp([0-7])_pp0_tp0_dcp0_", path.name)
        if not m or int(m[1]) in ranks:
            raise ValueError("Unknown or duplicate DP rank")
        with gzip.open(path) as f:
            ranks[int(m[1])] = windows(json.load(f)["traceEvents"])
    if set(ranks) != set(range(8)):
        raise ValueError("Require all eight rank files")
    return {
        "grouped": grouped([x for steps in ranks.values() for x in steps]),
        "ranks": ranks,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    data = check_graphs(args.trial / "cc/graphs")
    if args.trace:
        env = json.loads((args.trial / "trial.json").read_text())["env"]
        if env.get("HIP_GRAPH_ACCUMULATE_DISPATCH") != "0":
            raise ValueError("Use a full HIP graph trace")
        data["gpu"] = read_traces(args.trial / "profiles")
    with args.output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(data["int8_sites"], data.get("gpu", {}).get("grouped", []))
