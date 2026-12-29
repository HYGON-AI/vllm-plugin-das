# SPDX-License-Identifier: Apache-2.0
"""Compare cold greedy outputs across identical input lengths on isolated D servers."""

import argparse
import hashlib
import json
import math
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from check_reuse import delta, snapshot
from compare_tokens import analyze_scores


def make_prompt(n):
    # Same final task, deterministic synthetic history. Classify by returned
    # token count, not by string length or assumed tokenization.
    history = "".join(f"item {i % 19} score {(i * 37) % 101}\n" for i in range(n))
    return (
        history
        + "The last label is blue. What is the last label? Reply with just the label."
    )


def probe(port, model, n):
    payload = {
        "model": model,
        "temperature": 0.0,
        "seed": 29,
        "max_completion_tokens": 12,
        "stream": False,
        "ignore_eos": True,
        "logprobs": True,
        "top_logprobs": 3,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "cache_salt": uuid.uuid4().hex,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": make_prompt(n)}]}
        ],
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=90) as response:
        r = json.load(response)
    ids = r["prompt_token_ids"]
    choice = r["choices"][0]
    tokens = choice["token_ids"]
    if (
        len(ids) != r["usage"]["prompt_tokens"]
        or not ids
        or len(tokens) != 12
        or r["usage"]["completion_tokens"] != 12
    ):
        raise RuntimeError("Incomplete prompt or output")
    return {
        "lines": n,
        "prompt_tokens": len(ids),
        "sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "tokens": tokens,
        "scores": analyze_scores(choice, tokens),
    }


def compare(a, b):
    if (a["sha"], a["prompt_tokens"], a["lines"]) != (
        b["sha"],
        b["prompt_tokens"],
        b["lines"],
    ):
        raise ValueError("Different input")
    for r in (a, b):
        if (
            r["pc"] != 0
            or len(r["tokens"]) != 12
            or len(r["scores"]) != 12
            or any(
                s["chosen_gap"] != 0
                or len(s["top"]) < 2
                or not math.isfinite(s["margin"])
                or not all(math.isfinite(p) for _, p in s["top"])
                for s in r["scores"]
            )
        ):
            raise ValueError("Incomplete cold greedy sample")
    diff = next(
        (
            i
            for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True))
            if x != y
        ),
        None,
    )
    common = 12 if diff is None else diff + 1
    margins = None if diff is None else [r["scores"][diff]["margin"] for r in (a, b)]
    top = [r["scores"][0]["top"][0] for r in (a, b)]
    return {
        "prompt_tokens": a["prompt_tokens"],
        "first_diff": diff,
        "margins": margins,
        "first_top": top,
        "max_top_logprob_delta_equal_prefix": max(
            abs(s["top"][0][1] - t["top"][0][1])
            for s, t in zip(a["scores"][:common], b["scores"][:common], strict=True)
        ),
    }


def run(port, model, out):
    out.mkdir(parents=True, exist_ok=False)
    summary = []
    for i, n in enumerate([0, 12, 48, 80, 200, 320, 640, 1600, 4096]):
        rows = []
        for j in range(2):
            stem = f"case{i}_{j}"
            a = snapshot(port, out / f"{stem}_before.txt")
            row = probe(port, model, n)
            b = snapshot(port, out / f"{stem}_after.txt")
            row["pc"] = delta(a, b, row["prompt_tokens"], True)
            (out / f"{stem}.json").write_text(json.dumps(row, allow_nan=False))
            rows.append(row)
        result = compare(*rows)
        print(json.dumps(result), flush=True)
        summary.append(result)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return int(any(x["first_diff"] is not None for x in summary))


def paired(left, right):
    def read(base, i, j):
        return json.loads((base / f"case{i}_{j}.json").read_text())

    rows = []
    for i in range(9):
        for base in (left, right):
            stats = compare(read(base, i, 0), read(base, i, 1))
            if stats["first_diff"] is not None:
                raise RuntimeError(f"Unstable server {base} case {i}")
        rows.append(compare(read(left, i, 0), read(right, i, 0)))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", type=int)
    mode.add_argument("--compare", type=Path, nargs=2)
    p.add_argument("--model", default="hy4-flash-int4-w4a8")
    args = p.parse_args()
    if args.compare:
        results = paired(*args.compare)
        with args.out.open("x") as f:
            json.dump(results, f, indent=2)
        raise SystemExit(int(any(x["first_diff"] is not None for x in results)))
    raise SystemExit(run(args.port, args.model, args.out))
