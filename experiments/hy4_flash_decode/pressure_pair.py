# SPDX-License-Identifier: Apache-2.0
"""Two TP4 services sharing one D replay set, split by request ID. Diagnostics only."""

import argparse
import hashlib
import json
import math
import statistics as stats
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from audit import audit
from pressure_d5 import geometry, snapshot
from replay import load_kit, read, require, save


def divide(data):
    rows = data.splitlines(keepends=True)
    require(
        len(rows) == 200 and all(v.strip() for v in rows), "Require exactly 200 prompts"
    )
    return [b"".join(rows[i::2]) for i in range(2)]


def validate(trials, bucket, c):
    require(
        len(trials) == 2
        and all(t["tp"] == 4 and t["dp"] == 1 and t["ep"] == 1 for t in trials),
        "Two regular TP4 services required",
    )
    require(
        trials[0]["files"] == trials[1]["files"] and trials[0]["files"],
        "Revision mismatch",
    )
    views = [geometry(t, bucket) for t in trials]
    require(views[0][1:] == views[1][1:], "Topology or budget mismatch")
    for key in (
        "--max-num-batched-tokens",
        "--max-model-len",
        "--gpu-memory-utilization",
        "--compilation-config",
        "--speculative-config",
    ):
        values = [t["argv"][t["argv"].index(key) + 1] for t in trials]
        if key == "--compilation-config":
            values = [json.loads(v) for v in values]
            for v in values:
                v.pop("cache_dir", None)
        require(values[0] == values[1], f"Service configuration differs for {key}")
    devices = [
        int(v) for t in trials for v in t["env"]["HIP_VISIBLE_DEVICES"].split(",")
    ]
    require(
        len(set(devices)) == len(devices) == 8 and min(devices) >= 0,
        "Overlapping TP ranks",
    )
    clients = [x[0] for x in views]
    require(
        clients[0].base_url != clients[1].base_url
        and clients[0].model_path == clients[1].model_path,
        "Check endpoints or tokenizer",
    )
    require(
        c % 2 == 0 and 2 <= c <= 2 * views[0][2], "Tier exceeds total active capacity"
    )
    return clients, views[0][-2], views[0][-1]


def p99(xs):
    ys = sorted(xs)
    i = 0.99 * (len(ys) - 1)
    j = int(i)
    return ys[j] + (i - j) * (ys[math.ceil(i)] - ys[j])


def combine(rows, checks, c, length, target, bucket, peaks):
    require(
        len(checks) == len(rows) == 2
        and all(c0["clean"] and c0["active_engines"] == 1 for c0 in checks),
        "Cache or preemption",
    )
    accepted = attempts = hits = queries = 0
    start, end, ttfts, tpots = [], [], [], []
    for r, ck in zip(rows, checks, strict=True):
        require(
            r["completed"] == 100
            and r["failed"] == 0
            and r["total_output_tokens"] == 100 * length,
            "Missing tokens",
        )
        require(
            len(r["ttfts"]) == len(r["start_times"]) == len(r["itls"]) == 100,
            "Missing timings",
        )
        st = min(r["start_times"])
        en = max(
            t + tt + sum(it)
            for t, tt, it in zip(r["start_times"], r["ttfts"], r["itls"], strict=True)
        )
        require(
            abs(en - st - r["duration"]) < 0.25 and r["duration"] > 0,
            "Client timing skew",
        )
        start.append(st)
        end.append(st + r["duration"])
        ttfts.extend(r["ttfts"])
        local = [sum(it) * 1000 / (length - 1) for it in r["itls"]]
        require(
            abs(stats.mean(local) - r["mean_tpot_ms"]) < 0.01, "Check output lengths"
        )
        tpots.extend(local)
        rank = ck["by_engine"][0]
        accepted += rank["accepted"]
        attempts += rank["draft_tokens"]
        hits += rank["hits"]
        queries += rank["queries"]
    duration = max(end) - min(start)
    per_sec = 200 * length / duration
    overlap = max(0, min(end) - max(start)) / duration
    pc = hits / queries
    acc = accepted / attempts
    rate = per_sec * 60 / 8
    return {
        "strategy": "2 × TP4",
        "bucket": bucket,
        "concurrency": c,
        "per_replica": c // 2,
        "samples": 200,
        "completed": 200,
        "synthetic": True,
        "submission_grade": False,
        "wall": duration,
        "overlap": overlap,
        "tps": per_sec,
        "rps": 200 / duration,
        "tpm": rate,
        "fraction": rate / target,
        "pc": pc,
        "accept": acc,
        "tpot": stats.mean(tpots),
        "p99": p99(tpots),
        "ttft": stats.mean(ttfts) * 1000,
        "peak_running": peaks[0],
        "peak_waiting": peaks[1],
        "preemptions": 0,
        "valid_internal": overlap >= 0.90
        and pc >= 0.999
        and abs(acc - {"256k": 0.6915, "1m": 0.6084}[bucket]) < 0.01
        and peaks[0] == c,
    }


def run(a):
    trials = list(map(read, a.trials))
    clients, size, target = validate(trials, a.bucket, max(a.tiers))
    for c in a.tiers:
        validate(trials, a.bucket, c)
    kit = load_kit(a.kit, a.bucket, a.datasets)
    require(size == kit.PROTO["d_output_len"], "wrong protocol")
    data = divide((a.datasets / kit.D_FILE).read_bytes())
    out = a.out
    out.mkdir(exist_ok=False)
    save(
        out / "inputs.json",
        {
            "trials": list(map(str, a.trials)),
            "shard_sha256": [hashlib.sha256(d).hexdigest() for d in data],
        },
    )
    roots = [out / "a", out / "b"]
    for root, trial in zip(roots, trials, strict=True):
        root.mkdir()
        save(root / "trial.json", trial)

    def snap(i):
        with urlopen(clients[i].base_url + "/metrics", timeout=5) as f:
            return snapshot(f.read().decode(), 1)

    with (
        tempfile.TemporaryDirectory(dir=out) as scratch,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        ds = []
        for i, d in enumerate(data):
            p = Path(scratch) / f"set{i}.jsonl"
            p.write_bytes(d)
            ds.append(str(p))

        def load(k, c, length):
            def counter(i, when):
                kit.scrape_snapshot(
                    clients[i].base_url + "/metrics",
                    kit.HIT + kit.PRE + kit.SPEC,
                    str(roots[i] / f"{k}_{when}.txt"),
                )

            for i in range(2):
                m = snap(i)
                require(
                    not any(m["num_requests_running"] + m["num_requests_waiting"]),
                    "Busy",
                )
                counter(i, "before")
            pct = "ttft,tpot,itl,e2el" if length > 1 else "ttft,e2el"
            fut = [
                pool.submit(
                    kit.bench,
                    clients[i],
                    ds[i],
                    c // 2,
                    length,
                    100,
                    2,
                    str(roots[i]),
                    k,
                    pct,
                )
                for i in range(2)
            ]
            samples = []
            while not all(f.done() for f in fut):
                time.sleep(0.35)
                try:
                    ranks = list(pool.map(snap, range(2)))
                    samples.append(
                        [
                            time.time(),
                            *[
                                sum(sum(m[key]) for m in ranks)
                                for key in (
                                    "num_requests_running",
                                    "num_requests_waiting",
                                )
                            ],
                        ]
                    )
                except (TimeoutError, OSError):
                    continue
            for i in range(2):
                counter(i, "after")
            rows = [f.result() for f in fut]
            require(all(r["completed"] == 100 for r in rows), "incomplete pair")
            save(out / f"{k}_samples.json", samples)
            if length == 1:
                return
            checks = [audit(p, 1)[k] for p in roots]
            save(out / f"{k}_checks.json", checks)
            require(bool(samples), "no sampled load")
            result = combine(
                rows,
                checks,
                c,
                length,
                target,
                a.bucket,
                [max(x[i] for x in samples) for i in (1, 2)],
            )
            save(out / f"{k}_summary.json", result)
            print(k, json.dumps(result), flush=True)

        load("fill", 8, 1)
        for c in a.tiers:
            for rep in range(1, a.repeat + 1):
                load(f"touch{c}r{rep}", 8, 1)
                load(f"c{c}r{rep}", c, size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", nargs=2, type=Path, required=True)
    p.add_argument("--tiers", nargs="+", type=int, required=True)
    p.add_argument("--repeat", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--bucket", choices=("256k", "1m"), required=True)
    for f in ("kit", "datasets", "out"):
        p.add_argument("--" + f, type=Path, required=True)
    run(p.parse_args())
