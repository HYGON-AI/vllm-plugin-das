# SPDX-License-Identifier: Apache-2.0
"""Run non-qualifying large concurrency diagnostics alongside unchanged pdbench results."""

import argparse
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

from audit import audit
from replay import load_kit


def geometry(trial, bucket, events=False):
    if trial.get("env", {}).get("HY4_EP8_SAMPLE_EVENTS", "0") != (
        "1" if events else "0"
    ):
        raise ValueError("Keep event probes separate from normal pressure tests")
    if events and (trial["tp"], trial["dp"], trial["ep"]) != (1, 8, 8):
        raise ValueError("Events require EP8")

    def get(flag):
        return trial["argv"][trial["argv"].index("--" + flag) + 1]

    tp, dp, cards = (trial[k] for k in ("tp", "dp", "cards"))
    limits = {"256k": (4.4575, 848, 110000), "1m": (4.042, 524, 45000)}
    al, tokens, target = limits[bucket]
    spec = json.loads(get("speculative-config"))
    if not (
        tp * dp == cards
        and trial["ep"] in (1, cards)
        and int(get("tensor-parallel-size")) == tp
        and int(get("data-parallel-size")) == dp
        and spec["method"] == "dfly"
        and spec["num_speculative_tokens"] == 5
        and spec["rejection_sample_method"] == "synthetic"
        and spec["synthetic_acceptance_length"] == al
        and spec["draft_sample_method"] == "greedy"
        and "--enable-prefix-caching" in trial["argv"]
        and "--profiler-config" not in trial["argv"]
    ):
        raise ValueError("Check topology, profile and DFly5 synthetic length")
    n = int(get("max-num-seqs"))
    active = (
        int(get("max-num-active-seqs"))
        if "--max-num-active-seqs" in trial["argv"]
        else n
    )
    if not 0 < active <= n:
        raise ValueError("bad scheduler setting")
    cfg = SimpleNamespace(
        base_url="http://127.0.0.1:" + get("port"),
        model_path=get("tokenizer"),
        served_model_name=get("served-model-name"),
        keep_texts=False,
    )
    return cfg, dp, active * dp, cards, al, tokens, target


def snapshot(text, dp):
    result = {}
    for name in ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"):
        values = [
            float(l.split()[-1])
            for l in text.splitlines()
            if l.startswith("vllm:" + name + "{")
        ]
        if len(values) != dp:
            raise ValueError("Missing engine metrics for " + name)
        result[name] = values
    return result


def diagnostic(args):
    trial = json.loads(args.trial.read_text())
    cfg, dp, cap, cards, al, tokens, target = geometry(trial, args.bucket, args.events)
    kit = load_kit(args.kit, args.bucket, args.datasets)
    if not (tokens == kit.PROTO["d_output_len"] and kit.PROTO["d_hit_min"] >= 0.999):
        raise ValueError("unexpected profile")
    ds = str(args.datasets / kit.D_FILE)
    count = min(kit.n_lines(ds), kit.PROTO["fill_n_max"])
    if count != 200 or max(args.tiers) > count:
        raise ValueError("unexpected replay set")
    if max(args.tiers) > cap:
        raise ValueError(f"requested concurrency larger than active capacity {cap}")
    root = args.out
    root.mkdir(exist_ok=False)

    def store(name, obj):
        with (root / name).open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)

    store("trial.json", trial)

    def sample():
        with urlopen(cfg.base_url + "/metrics", timeout=5) as response:
            return snapshot(response.read().decode(), dp)

    if any(
        sum(v) > 0 for name, v in sample().items() if name.startswith("num_requests")
    ):
        raise RuntimeError("Other requests in flight")

    def run(name, c, length):
        live = []
        stop = threading.Event()

        def track():
            while not stop.wait(2):
                try:
                    values = sample()
                except (OSError, ValueError) as error:
                    values = {"error": str(error)}
                live.append(dict(wall=time.time(), **values))

        counters = kit.HIT + kit.PRE + kit.SPEC

        def snap(when):
            return kit.scrape_snapshot(
                cfg.base_url + "/metrics",
                counters,
                str(root / (name + "_" + when + ".txt")),
            )[0]

        a = snap("before")
        thread = threading.Thread(target=track, daemon=True)
        thread.start()
        pct = "ttft,tpot,itl,e2el" if length > 1 else "ttft,e2el"
        try:
            r = kit.bench(cfg, ds, c, length, count, 2, str(root), name, pct)
        finally:
            stop.set()
            thread.join(7)
            store(name + "_live.json", live)
        b = snap("after")

        def delta(key):
            return kit.delta(a, b, key)

        pc = kit.ratio(delta(kit.HIT[0]), delta(kit.HIT[1]))
        pre = delta(kit.PRE[0])
        if r["completed"] != count or pre:
            raise RuntimeError("Failures or preemptions")
        if length == 1:
            return
        check = audit(root, dp)[name]
        accept = kit.ratio(delta(kit.SPEC[1]), delta(kit.SPEC[0]))
        tpm = 60 * r["output_throughput"] / cards
        ok = bool(
            pc is not None
            and pc >= kit.PROTO["d_hit_min"]
            and check["clean"]
            and accept is not None
            and abs(accept - (al - 1) / 5) < 0.01
            and r["total_output_tokens"] == count * length
        )
        valid = [v for v in live if "error" not in v]

        def peak(key):
            return max((sum(v[key]) for v in valid), default=None)

        data = {
            "submission_grade": False,
            "scope": "pressure test outside contiguous capacity",
            "bucket": args.bucket,
            "tp": trial["tp"],
            "dp": dp,
            "cards": cards,
            "ep": trial["ep"],
            "active_capacity": cap,
            "concurrency": c,
            "completed": r["completed"],
            "samples": count,
            "synthetic": True,
            "drafts": 5,
            "accept": accept,
            "p99": r["p99_tpot_ms"],
            "tpot": r["mean_tpot_ms"],
            "ttft": r["mean_ttft_ms"],
            "pc": pc,
            "preemptions": pre,
            "tps": r["output_throughput"],
            "rps": r["request_throughput"],
            "tpm": tpm,
            "fraction": tpm / target,
            "peak_running": peak("num_requests_running"),
            "peak_waiting": peak("num_requests_waiting"),
            "valid_internal": ok and not args.events,
            "events": args.events,
            "requests_verified": ok,
            "by_engine": check,
            "minimum_requests_per_tier": 10 * c,
        }
        store(name + "_summary.json", data)
        print(
            time.ctime(),
            name,
            {k: v for k, v in data.items() if k != "by_engine"},
            flush=True,
        )
        if not ok:
            raise RuntimeError("Unclean pressure test, see summary")

    run("fill", max(dp, 4), 1)
    for c in args.tiers:
        for i in range(1, args.repeat + 1):
            run(f"touch{c}r{i}", 4, 1)
            run(f"c{c}r{i}", c, tokens)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("kit", "trial", "out", "datasets"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--tiers", type=int, nargs="+", required=True)
    p.add_argument("--repeat", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--bucket", choices=["256k", "1m"], required=True)
    p.add_argument("--events", action="store_true")
    diagnostic(p.parse_args())
