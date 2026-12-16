#!/usr/bin/env python3
"""127-only single-D diagnostic. No proxy, peer, KV parameters, or cache resets."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import threading
import time
import uuid

import requests

import role_metrics

BASE = "http://127.0.0.1:29430"
MODEL = "hy4-flash-int4-w4a8"
CARDS = 16
PROFILES = {"256k": (103680, 98960, 848), "1m": (306688, 288912, 524)}
BUCKET = "256k"
LENGTH, PREFIX, OUTPUT = PROFILES[BUCKET]


def select(bucket):
    """One profile per invocation. Choose prior to creating worker threads."""
    global BUCKET, LENGTH, PREFIX, OUTPUT
    LENGTH, PREFIX, OUTPUT = PROFILES[bucket]
    BUCKET = bucket



LOCAL = threading.local()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tokens(count, seed):
    rng = random.Random(seed)
    return ",".join(str(rng.randrange(1024, 51024)) for _ in range(count)).encode()


def session():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        LOCAL.http.trust_env = False
    return LOCAL.http


def get(path):
    with session().get(BASE + path, timeout=(3, 12), allow_redirects=False) as res:
        if res.status_code != 200:
            raise RuntimeError(f"{path} got HTTP {res.status_code}")
        return res.text


def snapshot(path, before=None, n=0):
    until = time.monotonic() + 20
    while True:
        text = get("/metrics")
        m = role_metrics.parse(text) if before is None else role_metrics.delta(before, text)
        if m["running"] == m["waiting"] == 0 and (before is None or m["requests"] == n):
            break
        if time.monotonic() > until:
            path.write_text(text)
            raise RuntimeError(f"Not isolated or metrics missing {m}")
        time.sleep(.4)
    path.write_text(text)
    return text


def payload(prompt, output, salt):
    settings = dict(model=MODEL, temperature=.9, seed=0, stream=True, ignore_eos=True,
                    cache_salt=salt, max_tokens=output,
                    stream_options=dict(include_usage=True, continuous_usage_stats=True))
    return json.dumps(settings).encode()[:-1] + b',"prompt":[' + prompt + b']}'


def one(index, body, size, output):
    rank = index % CARDS
    start = time.monotonic()
    first = last = None
    count, done = 0, False
    headers = {"Content-Type": "application/json", "X-Request-Id": uuid.uuid4().hex,
               "X-data-parallel-rank": str(rank)}
    with session().post(BASE + "/v1/completions", data=body, headers=headers, stream=True,
                        timeout=(5, 9000 if size == LENGTH and output == 1 else 900), allow_redirects=False) as res:
        if res.status_code != 200:
            raise RuntimeError(f"HTTP {res.status_code} {res.text[:240]}")
        for line in res.iter_lines(chunk_size=None):
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(str(event["error"])[:240])
            usage = event.get("usage")
            if not usage:
                continue
            if usage["prompt_tokens"] != size:
                raise ValueError(("input tokens", usage["prompt_tokens"], size))
            if usage["completion_tokens"] > count:
                count = usage["completion_tokens"]
                last = time.monotonic()
                first = first or last
    if not done or count != output or not first or (output > 1 and last == first):
        raise RuntimeError(("stream usage mismatch", done, count, output, index))
    return dict(index=index, rank=rank, input=size, output=count,
                ttft_ms=(first-start)*1000,
                tpot_ms=(last-first)*1000/(count-1) if count > 1 else None,
                e2e_ms=(time.monotonic()-start)*1000)


def summarize(label, n, size, output, elapsed, rows, diff, offset):
    issues = []
    for k, expected in (("requests", n), ("generated", n*output), ("prompt_tokens", n*size),
                        ("queries", n*size), ("preemptions", 0), ("external_hits", 0)):
        if diff[k] != expected:
            issues.append(f"{k}={diff[k]} expected {expected}")
    dist = {str(i): 0 for i in range(CARDS)}
    for i in range(offset, offset + n):
        dist[str(i % CARDS)] += size
    if diff["by_rank"] != dist:
        issues.append("DP rank count mismatch")
    hits, queries, computed = diff["hits"], diff["queries"], diff["computed"]
    if hits is None or not queries or not 0 <= hits <= queries or computed is None:
        issues.append("missing or invalid KV counts")
    pc = hits/queries if hits is not None and queries else None
    if label == "short_replay" and (pc is None or pc < .90):
        issues.append("short prompt not resident")
    if label == "fill_suffix" and (pc is None or pc < .93):
        issues.append("unexpected common-prefix misses")
    if label in ("retouch", "warmup", "bench", "repeat"):
        if pc is None or pc < .9975 or computed is None or computed > n*256:
            issues.append("D KV not resident within internal one-block tolerance")
    info = dict(phase=label, role="d", bucket=BUCKET, input=size, output=output,
                max_concurrency=min(n, CARDS), completed=len(rows), count=n, failed=n-len(rows),
                duration_s=elapsed, rps=len(rows)/elapsed, metrics=diff,
                observed_pc_pct=100*pc if pc is not None else None,
                meets_kit_hit_only=(pc is not None and pc >= .999),
                synthetic_comparison_only=True, customer_submission=False, cards=CARDS,
                output_tpm_per_card=sum(r["output"] for r in rows)*60/CARDS/elapsed)
    for k in ("ttft_ms", "tpot_ms", "e2e_ms"):
        vals = sorted(r[k] for r in rows if r[k] is not None)
        if vals:
            info["mean_"+k] = statistics.mean(vals)
            info["p95_"+k] = vals[math.ceil(.95*len(vals))-1]
    if diff["drafts"] and diff["accepted"] is not None:
        info["acceptance_pct"] = 100*diff["accepted"]/diff["drafts"]
    if label in ("bench", "repeat"):
        if abs(info.get("acceptance_pct", 0)-70) > 2:
            issues.append("DFly5 simulated 70% not confirmed")
        info["kit_latency_only"] = 0 < info.get("mean_tpot_ms", 0) <= 6.67
        info["internal_latency_ok"] = 0 < info.get("mean_tpot_ms", 0) <= 25
    info["issues"] = issues
    info["valid_internal_measurement"] = not issues and label in ("bench", "repeat")
    return info


def phase(out, label, prompts, size, output, salt, offset=0):
    path = out / label
    path.mkdir()
    bodies = [payload(prompt, output, salt) for prompt in prompts]
    n = len(bodies)
    print(time.strftime("%T"), label, n, "requests", size, output, flush=True)
    before = snapshot(path/"before.prom")
    rows = []
    stop = threading.Event()
    guard = threading.Lock()

    def worker(j):
        for i in range(j, n, CARDS):
            if stop.is_set() or (out.parent/"STOP").exists():
                raise InterruptedError("D benchmark stopped")
            try:
                row = one(offset+i, bodies[i], size, output)
            except BaseException:
                stop.set()
                raise
            with guard:
                rows.append(row)
                log.write(json.dumps(row) + "\n")
                if len(rows) % CARDS == 0 or len(rows) == n:
                    print(time.strftime("%T"), label, len(rows), "/", n, flush=True)

    with (path/"requests.jsonl").open("x", buffering=1) as log:
        with concurrent.futures.ThreadPoolExecutor(max_workers=CARDS) as pool:
            start = time.monotonic()
            tasks = [pool.submit(worker, j) for j in range(min(CARDS, n))]
            for task in concurrent.futures.as_completed(tasks):
                task.result()
            elapsed = time.monotonic()-start
    after = snapshot(path/"after.prom", before, n)
    result = summarize(label, n, size, output, elapsed, rows, role_metrics.delta(before, after), offset)
    save(path/"summary.json", result)
    print(json.dumps(result), flush=True)
    if result["issues"]:
        raise RuntimeError(f"{label}: {result['issues']}")
    return result


def run(root, out, count, repeats, short_only):
    state = json.loads((root/"state.json").read_text())
    plan = json.loads((root/"local_d_plan.json").read_text())
    if not (state["role"] == "d" and state["verification"] == "synthetic" and
            state["http_port"] == 29430 and state["wrapper_pid"] == plan["wrapper_pid"] and
            state["argv"] == plan["argv"] and state["service_pid"] > 1 and
            state["phase"] == "service_starting" and plan["version"] == "opt03tail"):
        raise RuntimeError("Local service launch state mismatch")
    model = json.loads(get("/v1/models"))["data"][0]
    if model["id"] != MODEL or model["max_model_len"] < LENGTH+OUTPUT:
        raise RuntimeError(f"Unexpected model or length {model}")
    salt = "night127-" + uuid.uuid4().hex
    save(out/"plan.json", dict(model=MODEL, role="d", cards=CARDS, version="opt03tail",
                               dp=16, ep=16, d_fly5_synthetic=.7, input=LENGTH, output=OUTPUT,
                               common_prefix=PREFIX, salt=salt, count=count, repeats=repeats,
                               method="internal token IDs, local KV fill, DP-affine direct replay",
                               request_rate="inf", temperature=.9, seed=0, streaming=True,
                               short_only=short_only, customer_submission=False))
    # A new service may initialise request counters lazily. A single untimed
    # request exercises the endpoint before taking strict per-rank deltas.
    snap = snapshot(out/"initial.prom")
    tiny = tokens(512, 1216)
    probe = one(0, payload(tiny, 8, salt), 512, 8)
    save(out/"probe.json", probe)
    # Wait for both completion and rank metrics before starting the first
    # strict delta. Counter families can be absent before the first request.
    before = role_metrics.parse(snap)
    until = time.monotonic()+20
    while True:
        probe_text = snapshot(out/"probe.prom")
        after = role_metrics.parse(probe_text)
        if (after["requests"] == (before["requests"] or 0)+1 and
                after["queries"] == (before["queries"] or 0)+512 and
                after["generated"] == (before["generated"] or 0)+8):
            break
        if time.monotonic() > until:
            raise RuntimeError("Initial usage counters incomplete, or service not isolated")
        time.sleep(.25)
    short = [tokens(4097, 4000+i) for i in range(CARDS)]
    phase(out, "short_seed", short, 4097, 1, salt)
    phase(out, "short_replay", short, 4097, 32, salt)
    if short_only:
        return []
    base = tokens(PREFIX, 413) + b","
    prompts = [base + tokens(LENGTH-PREFIX, 2037+i) for i in range(count)]
    # Prime the shared prefix once on each replica and wait until resident.
    phase(out, "fill_first", prompts[:CARDS], LENGTH, 1, salt)
    if count > CARDS:
        phase(out, "fill_suffix", prompts[CARDS:], LENGTH, 1, salt, CARDS)
    phase(out, "retouch", prompts, LENGTH, 1, salt)
    phase(out, "warmup", prompts[:2], LENGTH, OUTPUT, salt)
    return [phase(out, label, prompts, LENGTH, OUTPUT, salt)
            for label in ("bench", "repeat")[:repeats]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--base", default=BASE, choices=[BASE])
    parser.add_argument("--timeout", type=int, default=1200, help="Whole client deadline in seconds")
    parser.add_argument("--bucket", choices=tuple(PROFILES), default="256k")
    parser.add_argument("--count", type=int, default=160, choices=(16, 32, 48, 80, 160))
    parser.add_argument("--repeats", type=int, default=1, choices=(1, 2))
    parser.add_argument("--short-only", action="store_true")
    a = parser.parse_args()
    select(a.bucket)
    if not 1 <= a.timeout <= 14400:
        parser.error("timeout must be within 1..14400 seconds")
    root = a.run_dir.resolve()
    out = root / (("smoke" if a.short_only else "bench") + ("_1m" if BUCKET == "1m" else ""))
    out.mkdir(exist_ok=False)
    marker = (out/"deadline.txt").open("xb")

    def deadline(*_):
        os.write(marker.fileno(), b"Client deadline reached, incomplete run, do not score.\n")
        os._exit(124)

    signal.signal(signal.SIGALRM, deadline)
    signal.signal(signal.SIGTERM, deadline)
    signal.alarm(a.timeout)
    try:
        results = run(root, out, a.count, a.repeats, a.short_only)
        save(out/"summary.json", dict(complete=True, measurements=results, customer_submission=False))
    except BaseException as e:
        save(out/"error.json", dict(complete=False, error=repr(e)[:1000]))
        raise
    finally:
        signal.alarm(0)
        marker.close()


if __name__ == "__main__":
    main()
