# SPDX-License-Identifier: Apache-2.0
"""Vary a separate leading request. Keep the measured chat prompt unchanged.

A leading request's length modulo the scheduler budget is a controlled input,
not proof of the actual batch schedule. Run separately from performance tests.
"""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from audit_cache_history import diff
from check_reuse import delta, snapshot
from compare_tokens import sample


def leader(port, model, n):
    payload = {
        "model": model,
        "prompt": [100 + (i % 113) for i in range(n)],
        "temperature": 0.0,
        "seed": 29,
        "ignore_eos": True,
        "max_tokens": 1,
        "add_special_tokens": False,
        "cache_salt": uuid.uuid4().hex,
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as f:
        usage = json.load(f)["usage"]
    if usage["prompt_tokens"] != n or usage["completion_tokens"] != 1:
        raise ValueError("Leading request length changed")
    return time.monotonic()


def summarize(rows):
    if not rows or rows[0]["leader_tokens"] != 0:
        raise ValueError("Require serial anchor")
    results = []
    base = rows[0]["replay"]
    for row in rows:
        n = row["leader_tokens"]
        if n and not (0 < row["start"] < row["leader_end"] < row["end"]):
            raise ValueError("Leading request did not overlap as intended")
        for key in ("fill", "replay", "repeat"):
            item = row[key]
            count = 1 if key == "fill" else 32
            if (
                item["prompt_sha256"] != base["prompt_sha256"]
                or item["prompt_tokens"] != base["prompt_tokens"]
                or len(item["tokens"]) != count
                or len(item["scores"]) != count
                or any(s["chosen_gap"] != 0 for s in item["scores"])
            ):
                raise ValueError(
                    "Different prompt, missing scores, or non-greedy response"
                )

        def first(a, b):
            d = diff(a, b)
            return d + 1 if d is not None else None

        results.append(
            {
                "leader_tokens": n,
                "leader_mod_512": n % 512 if n else None,
                "first_diff": first(base, row["replay"]),
                "repeat_diff": first(row["replay"], row["repeat"]),
                "cold_hot_match": row["fill"]["tokens"][0]
                == row["replay"]["tokens"][0],
                "first_margin": row["replay"]["scores"][0]["margin"],
                "hot_pc": row["pc"],
            }
        )
    return results


def run(a):
    with a.data.open() as f:
        next(f)
        prompt = json.loads(next(f))["prompt"]
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for j, n in enumerate((0, 8192, 8289, 8288, 8320, 8386, 8289, 8192)):
        salt = uuid.uuid4().hex

        def snap(key, j=j):
            return snapshot(a.port, a.out / f"{j}_{key}.txt")

        def get(count, salt=salt):
            return sample(a.port, a.model, prompt, count, True, cache_salt=salt)

        r = {"leader_tokens": n}
        before = snap("before")
        begin = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as pool:
            if n:
                task = pool.submit(leader, a.port, a.model, n)
                time.sleep(0.35)
            r["start"] = time.monotonic() - begin
            r["fill"] = get(1)
            r["end"] = time.monotonic() - begin
            if n:
                r["leader_end"] = task.result() - begin
        length = r["fill"]["prompt_tokens"]
        delta(before, snap("after"), length + n, True)
        r["pc"] = []
        for label in ("replay", "repeat"):
            before = snap(label + "_before")
            r[label] = get(32)
            r["pc"].append(delta(before, snap(label + "_after"), length, False))
        rows.append(r)
        (a.out / f"{j}.json").write_text(json.dumps(r))
        result = summarize(rows)
        (a.out / "summary.json").write_text(json.dumps(result, indent=2))
        print(result[-1], flush=True)
    return int(
        any(
            r["first_diff"] or r["repeat_diff"] or not r["cold_hot_match"]
            for r in result
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default="hy4-flash-int4-w4a8")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    raise SystemExit(run(p.parse_args()))
