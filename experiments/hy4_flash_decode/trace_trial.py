# SPDX-License-Identifier: Apache-2.0
"""Capture the live, warmed D graph on a dedicated local trial. Never score it."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from analyze_d_trace import run
from audit import audit
from replay import load_kit, read, require, save, warm


def decode_shape(names, width):
    rows = []
    for name in names:
        m = re.fullmatch(r"execute_context_0\(0\)_generation_(\d+)\((\d+)\)", name)
        require(m and int(m[1]) > 0, f"Prefill or idle step: {name}")
        require(int(m[2]) == int(m[1]) * width, f"Nonuniform step: {name}")
        rows.append(int(m[1]))
    require(len(rows) >= 4 and len(set(rows)) == 1, f"Short or unstable window: {rows}")
    return rows


def profile_args(trial, *, synthetic_bucket=None):
    argv = trial["argv"]

    def flag(key):
        return argv[argv.index(key) + 1]

    tp, dp = trial["tp"], trial["dp"]
    require(
        flag("--host") == "127.0.0.1" and trial["cards"] == tp * dp,
        "Dedicated loopback required",
    )
    if synthetic_bucket is None:
        require((tp, dp) == (4, 1), "Use dedicated TP4")
    else:
        require(
            (tp, dp) in ((4, 1), (1, 8), (2, 4))
            and int(flag("--tensor-parallel-size")) == tp
            and int(flag("--data-parallel-size")) == dp
            and trial["env"].get("HIP_GRAPH_ACCUMULATE_DISPATCH") == "0"
            and trial["ep"] == (1 if dp == 1 else 8)
            and ("--enable-expert-parallel" in argv) == (dp > 1)
            and "--enable-prefix-caching" in argv,
            "Recheck topology and graph capture flags",
        )
    cfg = json.loads(flag("--profiler-config"))
    spec = json.loads(flag("--speculative-config"))
    require(
        cfg["profiler"] == "torch"
        and cfg["torch_profiler_record_shapes"]
        and cfg["max_iterations"] >= 5,
        "Need shapes and five steps",
    )
    require(
        spec["method"] == "dfly" and not spec.get("enable_adaptive_verification"),
        "Fixed-width DFly only",
    )
    if synthetic_bucket is None:
        require(
            spec["rejection_sample_method"] == "standard"
            and "synthetic_acceptance_length" not in spec,
            "Need standard DFly",
        )
    else:
        require(
            synthetic_bucket in ("256k", "1m")
            and spec["num_speculative_tokens"] == 5
            and spec["rejection_sample_method"] == "synthetic"
            and spec["draft_sample_method"] == "greedy"
            and spec["synthetic_acceptance_length"]
            == {"256k": 4.4575, "1m": 4.042}[synthetic_bucket],
            "Check bucket and synthetic acceptance",
        )
    client = SimpleNamespace(
        base_url="http://127.0.0.1:" + str(int(flag("--port"))),
        model_path=flag("--tokenizer"),
        served_model_name=flag("--served-model-name"),
        keep_texts=False,
    )
    return client, Path(cfg["torch_profiler_dir"]), 1 + spec["num_speculative_tokens"]


def main(args):
    trial = read(args.trial)
    synth = args.synthetic_d5
    dp, tp = trial["dp"], trial["tp"]
    client, folder, width = profile_args(
        trial, synthetic_bucket=args.bucket if synth else None
    )
    require(not list(folder.rglob("*.pt.trace.json.gz")), "Use fresh profile dir")
    kit = load_kit(args.kit, args.bucket, args.datasets)
    c = args.concurrency
    require(
        dp <= c <= dp * int(trial["argv"][trial["argv"].index("--max-num-seqs") + 1])
        and c % dp == 0,
        "Invalid tier",
    )
    args.tiers = [c]
    args.warm_samples = 16
    args.warm_rounds = 5
    args.out.mkdir(parents=True)
    save(args.out / "trial.json", trial)
    opener = build_opener(ProxyHandler({}))

    def api(path, body=None):
        req = Request(
            client.base_url + "/" + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=8 if body is None else 240) as response:
            return response.read().decode()

    def snap(label=None):
        content = api("metrics")
        if label:
            (args.out / f"diagnostic_{label}.txt").write_text(content)

        def get(k):
            vals = [
                float(r.split()[-1])
                for r in content.splitlines()
                if r.startswith("vllm:" + k + "{")
            ]
            require(len(vals) == dp, "Unexpected metric " + k)
            if (
                k == "num_requests_running"
                and dp > 1
                and sum(vals) > 0
                and min(vals) != max(vals)
            ):
                return -1
            return sum(vals)

        return get("num_requests_running"), get("time_to_first_token_seconds_count")

    require(snap()[0] == 0, "Busy service")
    n = max(2 * c, 4)
    if synth:
        ds = str(args.datasets / kit.D_FILE)
        for k in ["fill", "touch"]:
            row = kit.bench(client, ds, dp, 1, n, 2, str(args.out), k, "ttft,e2el")
            require(row["completed"] == n, "Incomplete prefill")
        print("Diagnostic warm cache ready", c, flush=True)
    else:
        warm(args, kit, client, 1)
    prefix = "dtrial_" + uuid4().hex[:10]
    cmd = kit.client_cmd(
        client,
        str(args.datasets / kit.D_FILE),
        c,
        kit.PROTO["d_output_len"],
        n,
        2,
        str(args.out),
        "diagnostic",
        "ttft,tpot,itl,e2el",
    )
    running, initial = snap("before")
    require(not running, "Concurrent requests")
    triggered = False
    with (args.out / "client.log").open("x") as log:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < deadline:
                running, count = snap()
                if count >= initial + 2 + c and running == c:
                    time.sleep(1)
                    if snap()[0] != c:
                        continue
                    api(
                        "start_profile", {"profile_prefix": prefix, "max_iterations": 5}
                    )
                    triggered = True
                    try:
                        time.sleep(3)
                    finally:
                        api("stop_profile", {})
                    break
                time.sleep(0.25)
            require(triggered and proc.wait(timeout=600) == 0, "Incomplete capture")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=60)
    snap("after")
    result = read(args.out / "diagnostic.json")
    result.pop("generated_texts", None)
    save(args.out / "diagnostic.json", result)
    require(result["completed"] == n, "Diagnostic client failures")
    checks = audit(args.out, dp)["diagnostic"]
    save(args.out / "checks.json", checks)
    require(
        checks["clean"] and checks["active_engines"] == dp,
        "Cache, speculation or preemption check failed",
    )
    require(
        all(prefix in f.name for f in folder.rglob("*.pt.trace.json.gz")),
        "Unexpected profile",
    )
    ranks = run(folder, dp, tp, 60)
    save(args.out / "ranks.json", ranks)
    for rank in ranks.values():
        rows = decode_shape(rank["contexts"], width)
        require(rows == [c // dp] * 5, f"Captured {rows} at requested C={c}")
    print("Verified diagnostic only", tp, dp, args.bucket, c, checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("trial", "out", "datasets", "kit"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--bucket", choices=("256k", "1m"), required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--synthetic-d5", action="store_true")
    main(parser.parse_args())
