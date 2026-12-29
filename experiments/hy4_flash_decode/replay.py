# SPDX-License-Identifier: Apache-2.0
"""Warm and run the pinned customer D kit against an isolated candidate."""

import argparse
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import yaml

from audit import audit

KIT_SHA = "e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672"
TARGETS = {"256k": (848, 110000), "1m": (524, 45000)}


def require(test, msg):
    if not test:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_kit(path, bucket, datasets):
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == KIT_SHA,
        "Review client revision",
    )
    spec = importlib.util.spec_from_file_location("pdbench", path)
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    kit.select_profile("hy4-flash-" + bucket)
    require(
        kit.PROTO["tpot_slo_ms"] == 6.67
        and kit.PROTO["d_output_len"] == TARGETS[bucket][0],
        "Wrong benchmark profile",
    )
    require(
        kit.fingerprint(str(datasets)) == kit.PROTO["expected_fingerprint"],
        "Customer dataset fingerprint mismatch",
    )
    return kit


def prepare(args, trial, kit):
    argv = trial["argv"]

    def get(flag):
        return argv[argv.index("--" + flag) + 1]

    dp, tp = trial["dp"], trial["tp"]
    require(
        tp * dp == trial["cards"]
        and int(get("data-parallel-size")) == dp
        and int(get("tensor-parallel-size")) == tp,
        "Incorrect card denominator",
    )
    require("--enable-prefix-caching" in argv, "APC is required")
    require("--profiler-config" not in argv, "Use a separate profiling run")
    spec = json.loads(get("speculative-config"))
    require(
        spec["method"] == "dfly" and spec["rejection_sample_method"] == "standard",
        "D sweep expects standard rejection sampling",
    )
    url = "http://127.0.0.1:" + get("port")
    with urlopen(url + "/health", timeout=10) as r:
        require(r.status == 200, "Health check failed")
    log = args.log.read_text(errors="replace")
    require(
        "GPU KV cache size" in log
        and "HY4 source " + trial["env"]["PYTHONPATH"] in log,
        "Check model source and KV capacity",
    )
    if dp > 1:
        require(
            f"HY4 local full-prompt affinity enabled DP{dp}" in log, "Missing affinity"
        )
    client = SimpleNamespace(
        base_url=url,
        model_path=get("tokenizer"),
        served_model_name=get("served-model-name"),
        keep_texts=False,
    )
    manifest = yaml.safe_load(args.manifest.read_text())
    require(manifest["profile"] == kit.PROTO["profile"], "Wrong template profile")
    manifest["hardware"]["gpu_count"] = trial["cards"]
    manifest["run_id"] = args.out.name + "-" + args.bucket
    manifest["endpoints"]["d"] = url
    manifest["serve"].update(
        d_cmd=shlex.join(argv),
        tp=trial["cards"],
        p_cmd="Unused",
        mtp_tokens=spec["num_speculative_tokens"],
        cudagraph=json.loads(get("compilation-config"))["cudagraph_mode"],
        other_optimizations=[
            get("moe-backend"),
            get("all2all-backend"),
            "DP replay affinity" if dp > 1 else "single replica",
        ],
    )
    manifest["serve"]["gpu_mem_util"]["d"] = float(get("gpu-memory-utilization"))
    manifest["engine"]["fork"] = args.revision
    manifest["engine"]["deviations"] = [
        f"Internal D only, W4A8. TP{tp} DP{dp} EP{trial['ep']}. serve.tp counts physical cards.",
        "Standard DFly rejection, warmed local replay, no P transfers. See trial.json for sources.",
        "Dedicated per-run compile directories. No accuracy claim.",
    ]
    manifest["attest"].update(
        exclusive_machine=args.exclusive, cold_compile_cache_cleared=args.cold
    )
    require(not kit.validate_manifest(manifest), kit.validate_manifest(manifest))
    return client, manifest


def check_capacity(args, kit):
    """Record C11/C12 before issuing requests. Keep kit checks on timed runs."""
    c = max(args.tiers)
    n = kit.d_fill_n(args.tiers, str(args.datasets))
    cfg = kit.PROTO
    available = kit.server_kv_tokens(str(args.log))
    need = (cfg["prefix_tokens"] + (n + c) * cfg["suffix_tokens"]) * cfg["kv_margin"]
    ok = available is not None and available >= need
    result = {
        "bucket": args.bucket,
        "concurrency": c,
        "fill": n,
        "available": available,
        "required": need,
        "passed": ok,
        "scope": "preflight only",
    }
    save(args.out / "capacity_preflight.json", result)
    require(ok, f"KV preflight failed C11/C12. No timed samples. {result}")


def warm(args, kit, client, dp):
    d = args.out / "warm"
    d.mkdir()
    n = kit.d_fill_n(args.tiers, str(args.datasets))
    gen = kit.PROTO["d_output_len"]
    c = max(args.tiers)
    ds = str(args.datasets / kit.D_FILE)
    counters = kit.HIT + kit.PRE + kit.SPEC

    def run(label, conc, count, length):
        snap = lambda when: kit.scrape_snapshot(
            client.base_url + "/metrics", counters, str(d / f"{label}_{when}.txt")
        )[0]
        a = snap("before")
        metrics = "ttft,tpot,itl,e2el" if length > 1 else "ttft,e2el"
        r = kit.bench(client, ds, conc, length, count, 2, str(d), label, metrics)
        b = snap("after")
        delta = lambda name: kit.delta(a, b, name)
        pc = kit.ratio(delta(kit.HIT[0]), delta(kit.HIT[1]))
        pre = delta(kit.PRE[0])
        row = {
            "label": label,
            "completed": r["completed"],
            "n": count,
            "pc": pc,
            "preemptions": pre,
            "ttft_ms": r.get("mean_ttft_ms"),
            "tpot_ms": r.get("mean_tpot_ms"),
            "acceptance": kit.ratio(delta(kit.SPEC[1]), delta(kit.SPEC[0])),
        }
        save(d / (label + "_summary.json"), row)
        print(time.ctime(), row, flush=True)
        require(r["completed"] == count and pre == 0, "Warm failures or preemptions")
        if length > 1:
            require(
                pc is not None
                and pc >= kit.PROTO["d_hit_min"]
                and audit(d, dp)[label]["clean"],
                "Unverified decode cache or DFly",
            )
        return row

    run("fill", max(4, dp), n, 1)
    run("touch", 4, n, 1)
    last = None
    for i in range(args.warm_rounds):
        row = run("full" + str(i), c, min(n, max(args.warm_samples, 2 * c, dp)), gen)
        if last and abs(row["tpot_ms"] / last - 1) <= 0.05:
            return
        last = row["tpot_ms"]
    raise RuntimeError("Unstable TPOT after configured warmups, inspect before timing")


def main(args):
    trial = read(args.trial)
    kit = load_kit(args.kit, args.bucket, args.datasets)
    require(all(1 <= c <= 20 for c in args.tiers), "Use standard D tiers 1..20")
    client, manifest = prepare(args, trial, kit)
    args.out.mkdir(parents=True)
    save(args.out / "manifest.json", manifest)
    save(args.out / "trial.json", trial)
    check_capacity(args, kit)
    warm(args, kit, client, trial["dp"])
    cmd = [
        sys.executable,
        "-Bu",
        str(args.kit),
        "run",
        "--role",
        "d",
        "--profile",
        manifest["profile"],
        "--base-url",
        client.base_url,
        "--model-path",
        client.model_path,
        "--served-model-name",
        client.served_model_name,
        "--dataset-dir",
        str(args.datasets),
        "--out",
        str(args.out / "timed"),
        "--tiers",
        " ".join(map(str, args.tiers)),
        "--repeat",
        "2",
        "--server-log",
        str(args.log),
        "--manifest",
        str(args.out / "manifest.json"),
        "--stop-after-fail",
        "0",
    ]
    save(args.out / "command.json", cmd)
    rc = subprocess.call(cmd)
    base = args.out / "timed" / "d_only"
    result = read(base / "result.json")
    stats = audit(base / "server_metrics", trial["dp"])
    save(args.out / "per_dp.json", stats)
    failed = [x["id"] for x in result["checks"] if x["status"] == "FAIL"]
    rows = []
    for r in result["tiers"]:
        c = r["concurrency"]
        row = {
            k: r.get(k)
            for k in (
                "concurrency",
                "completed",
                "num_prompts",
                "prefix_hit",
                "mean_ttft_ms",
                "mean_tpot_ms",
                "p99_tpot_ms",
                "mtp_accept",
                "preemptions",
                "single_card_output_tpm",
                "verdict",
            )
        }
        row["dp_checked"] = all(
            stats.get(f"c{c}_r{j}", {}).get("clean", False) for j in (1, 2)
        )
        row["target_frac"] = r["single_card_output_tpm"] / TARGETS[args.bucket][1]
        row["tpot_gap_ms"] = r["mean_tpot_ms"] - 6.67
        rows.append(row)
    summary = {"rc": rc, "failures": failed, "rows": rows}
    save(args.out / "audit.json", summary)
    print(summary, flush=True)
    return rc or int(bool(failed) or not rows or not all(r["dp_checked"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("kit", "trial", "manifest", "datasets", "log", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--bucket", required=True, choices=TARGETS)
    p.add_argument("--tiers", nargs="+", type=int, default=[4])
    p.add_argument("--warm-rounds", type=int, choices=range(2, 9), default=3)
    p.add_argument("--warm-samples", type=int, choices=range(8, 41), default=8)
    p.add_argument("--exclusive", action="store_true")
    p.add_argument("--cold", action="store_true")
    sys.exit(main(p.parse_args()))
