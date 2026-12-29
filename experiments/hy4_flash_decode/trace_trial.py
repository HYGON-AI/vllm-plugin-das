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


def profile_args(trial):
    argv = trial["argv"]

    def flag(key):
        return argv[argv.index(key) + 1]

    require(
        flag("--host") == "127.0.0.1"
        and trial["tp"] == 4
        and trial["dp"] == 1
        and trial["cards"] == 4,
        "Use dedicated loopback TP4",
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
        spec["method"] == "dfly"
        and spec["rejection_sample_method"] == "standard"
        and "synthetic_acceptance_length" not in spec
        and not spec.get("enable_adaptive_verification"),
        "Need standard fixed-width DFly",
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
    client, folder, width = profile_args(trial)
    require(not list(folder.rglob("*.pt.trace.json.gz")), "Use fresh profile dir")
    kit = load_kit(args.kit, args.bucket, args.datasets)
    c = args.concurrency
    require(
        1 <= c <= int(trial["argv"][trial["argv"].index("--max-num-seqs") + 1]),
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
            require(len(vals) == 1, "Unexpected metric " + k)
            return vals[0]

        return get("num_requests_running"), get("time_to_first_token_seconds_count")

    require(snap()[0] == 0, "Busy service")
    warm(args, kit, client, 1)
    prefix = "dtrial_" + uuid4().hex[:10]
    n = 2 * c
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
    checks = audit(args.out, 1)["diagnostic"]
    save(args.out / "checks.json", checks)
    require(
        checks["clean"] and checks["active_engines"] == 1,
        "Cache, speculation or preemption check failed",
    )
    require(
        all(prefix in f.name for f in folder.rglob("*.pt.trace.json.gz")),
        "Unexpected profile",
    )
    ranks = run(folder, 1, 4, 40)
    save(args.out / "ranks.json", ranks)
    for rank in ranks.values():
        rows = decode_shape(rank["contexts"], width)
        require(rows == [c] * 5, f"Captured {rows} at requested C={c}")
    print("Verified TP4 diagnostic only", args.bucket, c, checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("trial", "out", "datasets", "kit"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--bucket", choices=("256k", "1m"), required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    main(parser.parse_args())
