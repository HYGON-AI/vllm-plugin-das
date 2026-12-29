# SPDX-License-Identifier: Apache-2.0
"""Isolate first fill vs repeated KV reuse without clearing any other cache."""

import argparse
import json
import uuid
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

from audit import names, snap
from compare_tokens import compare, sample


def delta(a, b, length, cold):
    h, q, p = (b[0, k] - a[0, k] for k in names[:3])
    if q != length or p != 0 or not 0 <= h <= q:
        raise RuntimeError((h, q, p, length))
    if (cold and h != 0) or (not cold and h / q < 0.999):
        raise RuntimeError(("Unexpected salt or cache state", cold, h, q))
    return h / q


def snapshot(port, file):
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        text = response.read().decode()
    file.write_text(text)
    for k in ("num_requests_running", "num_requests_waiting"):
        rows = [
            float(r.split()[-1])
            for r in text.splitlines()
            if r.startswith(f"vllm:{k}{{")
        ]
        if rows != [0]:
            raise RuntimeError("Require an idle single-engine service")
    return snap(file)


def run(a):
    with a.data.open() as f:
        prompts = [json.loads(l)["prompt"] for l in islice(f, 3)]
    if len(prompts) != 3:
        raise ValueError("Missing prompt")
    a.out.mkdir(parents=True)
    report = []
    for i, prompt in enumerate(prompts):
        cases = []
        for group in range(2):
            salt = uuid.uuid4().hex
            for repeat in range(3):
                stem = f"p{i}_g{group}_r{repeat}"
                before = snapshot(a.port, a.out / f"{stem}_before.txt")
                row = sample(a.port, a.model, prompt, 32, True, cache_salt=salt)
                after = snapshot(a.port, a.out / f"{stem}_after.txt")
                (a.out / f"{stem}.json").write_text(json.dumps(row))
                row["pc"] = delta(before, after, row["prompt_tokens"], repeat == 0)
                cases.append(row)
        compare(cases)
        results = {
            "case": i,
            "prompt_sha256": cases[0]["prompt_sha256"],
            "pc": [r["pc"] for r in cases],
            "cold_vs_cold": compare([cases[0], cases[3]])[1],
            "cold_vs_reuse": [compare(cases[j : j + 3])[1:] for j in (0, 3)],
            "reuse_vs_reuse": compare([cases[j] for j in (1, 2, 4, 5)])[1:],
            "max_chosen_gap": max(
                s["chosen_gap"] for row in cases for s in row["scores"]
            ),
        }
        report.append(results)
        print(results, flush=True)
        (a.out / "summary.json").write_text(json.dumps(report, indent=2))
    return int(
        any(
            r["cold_vs_cold"] is not None
            or r["max_chosen_gap"] > 0
            or any(
                i is not None
                for i in r["reuse_vs_reuse"]
                + r["cold_vs_reuse"][0]
                + r["cold_vs_reuse"][1]
            )
            for r in report
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="hy4-flash-int4-w4a8")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))
