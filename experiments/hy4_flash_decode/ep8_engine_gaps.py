# SPDX-License-Identifier: Apache-2.0
"""Pair client gaps with two synchronized, per-engine Prometheus snapshots.

The engine snapshots can bracket a few warmup requests in addition to the
timed requests. They do not share timestamps with individual client chunks.
"""

import argparse
import json
import math
import re
from pathlib import Path

from ep8_arrivals import analyze

ITL = "inter_token_latency_seconds"
COUNT = ITL + "_count"
BUCKET = ITL + "_bucket"
REQUEST = "request_decode_time_seconds_count"
DRAFT = "spec_decode_num_draft_tokens_total"
DRAFTS = "spec_decode_num_drafts_total"
ACCEPT = "spec_decode_num_accepted_tokens_total"
PREFILL = "request_prefill_kv_computed_tokens"
HITS = "prefix_cache_hits_total"
QUERIES = "prefix_cache_queries_total"
PREEMPT = "num_preemptions_total"
KEYS = frozenset(
    (
        COUNT,
        BUCKET,
        REQUEST,
        DRAFT,
        DRAFTS,
        ACCEPT,
        PREFILL + "_sum",
        PREFILL + "_count",
        HITS,
        QUERIES,
        PREEMPT,
    )
)
METRIC = re.compile(r"vllm:(\w+)\{([^{}]+)\}\s+(\S+)")
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


def parse(lines):
    values = {}
    models = set()
    for line in lines:
        found = METRIC.fullmatch(line.strip())
        if not found:
            continue
        name, labels, raw = found.groups()
        if name not in KEYS:
            continue
        fields = dict(LABEL.findall(labels))
        if name == BUCKET and float(fields["le"]) != 0.1:
            continue
        models.add(fields["model_name"])
        rank = int(fields["engine"])
        x = float(raw)
        key = (name, rank)
        if key in values or not math.isfinite(x) or x < 0 or not x.is_integer():
            raise ValueError(f"Ambiguous or invalid {key}")
        values[key] = int(x)
    if len(models) != 1 or set(values) != {
        (name, i) for name in KEYS for i in range(8)
    }:
        raise ValueError(
            "Require one model and eight complete engine snapshots with a 100 ms ITL bucket"
        )
    return models.pop(), values


def delta(before, after):
    model, b = before
    if model != after[0]:
        raise ValueError("Model changed")
    a = after[1]
    by_engine = []
    for r in range(8):
        d = {k: a[k, r] - b[k, r] for k in KEYS}
        if (
            min(d.values()) < 0
            or d[BUCKET] > d[COUNT]
            or d[HITS] > d[QUERIES]
            or d[ACCEPT] > d[DRAFT]
            or d[DRAFT] != 5 * d[DRAFTS]
        ):
            raise ValueError(f"Inconsistent counters on engine {r}")
        by_engine.append(d)

    def total(k):
        return sum(d[k] for d in by_engine)

    if min(total(k) for k in [QUERIES, DRAFT, REQUEST, COUNT, PREFILL + "_count"]) <= 0:
        raise ValueError("Missing activity")
    slow = [d[COUNT] - d[BUCKET] for d in by_engine]
    return {
        "model": model,
        "engine_requests": [d[REQUEST] for d in by_engine],
        "engine_events": total(COUNT),
        "engine_gt100_ms": sum(slow),
        "engine_gt100_ms_by_rank": slow,
        "engine_gt100_pct": round(100 * sum(slow) / total(COUNT), 4),
        "measured_accept_pct": round(100 * total(ACCEPT) / total(DRAFT), 5),
        "pc_hit_pct": round(100 * total(HITS) / total(QUERIES), 5),
        "preemptions": total(PREEMPT),
        "computed_prompt_tokens_per_request": round(
            total(PREFILL + "_sum") / total(PREFILL + "_count"), 3
        ),
    }


def report(raw, prefix=None):
    raw = Path(raw)
    if prefix is None:
        stem = raw.stem
        primary = raw.with_suffix("")
        prefix = (
            primary
            if Path(str(primary) + "_before.txt").exists()
            else raw.parent / "server_metrics" / stem
        )

    def snapshot(when):
        with Path(f"{prefix}_{when}.txt").open() as f:
            return parse(f)

    stats = delta(snapshot("before"), snapshot("after"))
    client = analyze(json.loads(raw.read_text()))
    extra = sum(stats["engine_requests"]) - client["requests"]
    if extra not in (0, 2):
        raise ValueError(f"Unexpected requests outside client window: {extra}")
    return dict(client_file=raw.name, extra_requests=extra, **stats, client=client)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path, nargs="+")
    p.add_argument(
        "--snapshots", type=Path, help="Prefix without _before.txt or _after.txt"
    )
    args = p.parse_args()
    if args.snapshots and len(args.raw) != 1:
        p.error("Provide one client file with --snapshots")
    for raw in args.raw:
        print(json.dumps(report(raw, args.snapshots), allow_nan=False))
