# SPDX-License-Identifier: Apache-2.0
"""Compare within-service cold and previously populated cache histories.

No attribution to APC alone: batching, chunks, preceding requests and timing
also differ, and the ordinary smoke test does not sample per-request PC.
"""

import argparse
import json
import math
from pathlib import Path


def diff(a, b):
    if (a["prompt_tokens"], a["prompt_sha256"]) != (
        b["prompt_tokens"],
        b["prompt_sha256"],
    ):
        raise ValueError("Different prompt")
    if len(a["tokens"]) != 32 or len(b["tokens"]) != 32:
        raise ValueError("Incomplete response")
    return next(
        (
            i
            for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True))
            if x != y
        ),
        None,
    )


def compare(plain, scores, salted, pc):
    if len(plain) != 2 or len(scores) != 2 or len(salted) != 6 or len(pc) != 6:
        raise ValueError("Missing trials")
    if any((v != 0 if i % 3 == 0 else not 0.999 <= v <= 1) for i, v in enumerate(pc)):
        raise ValueError("Unexpected isolated cache hit")
    for entry in [*scores, *salted]:
        if len(entry["scores"]) != 32 or any(
            s["chosen_gap"] != 0 or not math.isfinite(s["margin"])
            for s in entry["scores"]
        ):
            raise ValueError("Invalid greedy choice")
    a, b = scores[0], salted[0]
    first = diff(a, b)
    ordinary = [diff(a, item) for item in (*plain, *scores)]
    isolated = [diff(b, item) for item in salted]
    return {
        "input_tokens": a["prompt_tokens"],
        "ordinary_repeat_ok": all(v is None for v in ordinary),
        "isolated_repeat_ok": all(v is None for v in isolated),
        "first_difference_one_based": None if first is None else first + 1,
        "top_two_margins": None
        if first is None
        else [r["scores"][first]["margin"] for r in (a, b)],
        "first_top_two_margin_delta": abs(
            a["scores"][0]["margin"] - b["scores"][0]["margin"]
        ),
        "salted_pc": pc,
    }


def run(root, name):
    def read(p):
        return json.loads(p.read_text())

    salt = root / (name + "_salt30")
    meta = read(salt / "summary.json")
    if len(meta) != 3:
        raise ValueError("Incomplete cases")
    out = []
    for i, m in enumerate(meta):
        ordinary = [
            [
                read(f)
                for f in sorted(
                    (root / (name + "_greedy_" + tag)).glob(f"prompt{i}_*.json")
                )
            ]
            for tag in ("plain", "scores")
        ]
        cold = [read(salt / f"p{i}_g{g}_r{r}.json") for g in range(2) for r in range(3)]
        if i != m["case"] or cold[0]["prompt_sha256"] != m["prompt_sha256"]:
            raise ValueError("Wrong isolated summary")
        out.append({"case": i, **compare(*ordinary, cold, m["pc"])})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    print(json.dumps({tag: run(args.root, tag) for tag in args.names}, indent=2))
