# SPDX-License-Identifier: Apache-2.0
"""Audit per-position DFly yield on complete local KV replays, outside timing."""

import argparse
import json
import math
import re
from pathlib import Path


def read(file, dp, width):
    out = {}
    for line in file.read_text().splitlines():
        m = re.fullmatch(
            r"vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|accepted_tokens_per_pos)_total\{(.*)\}\s+(\S+)",
            line,
        )
        if not m:
            continue
        engine = re.search(r'\bengine="(\d+)"', m[2])
        pos = re.search(r'\bposition="(\d+)"', m[2])
        if not engine or bool(pos) != (m[1] == "accepted_tokens_per_pos"):
            raise ValueError("Invalid engine or position label")
        key = int(engine[1]), int(pos[1]) if pos else m[1]
        val = float(m[3])
        if key in out or not math.isfinite(val) or not val.is_integer() or val < 0:
            raise ValueError(f"Invalid counter {key}")
        out[key] = int(val)
    expected = {
        (i, k)
        for i in range(dp)
        for k in ("drafts", "draft_tokens", "accepted_tokens", *range(width))
    }
    if set(out) != expected:
        raise ValueError(f"Unexpected counters {set(out) ^ expected}")
    return out


def summarize(files, dp, width, *, adaptive=False):
    submitted = 0
    tries = 0
    counts = [0] * width
    if dp < 1 or width < 1 or len(files) != len(set(files)):
        raise ValueError("Invalid DP, width or duplicate measurement")
    for f in files:
        b = read(f, dp, width)
        a = read(
            f.with_name(f.name.removesuffix("_after.txt") + "_before.txt"), dp, width
        )
        delta = {k: b[k] - a[k] for k in b}
        for i in range(dp):
            n = delta[i, "drafts"]
            row = [delta[i, j] for j in range(width)]
            issued = delta[i, "draft_tokens"]
            submitted += issued
            # Core can count an attempt with no valid slots after invalidation.
            # Each accepted prefix must fit the observed submitted budget.
            if not (
                (sum(row) <= issued <= n * width if adaptive else n * width == issued)
                and sum(row) == delta[i, "accepted_tokens"]
                and n >= max(row)
                and min(row) >= 0
                and sorted(row, reverse=True) == row
            ):
                raise ValueError(
                    f"Reset or inconsistent DFly counters in {f} engine {i}"
                )
            tries += n
            counts = [x + y for x, y in zip(counts, row, strict=True)]
    if not tries:
        raise ValueError("No drafts")
    total = tries + sum(counts)
    if adaptive:
        if submitted < 1:
            raise ValueError("No verified slots")
        return {
            "drafts": tries,
            "submitted": submitted,
            "mean_width": submitted / tries,
            "omitted_slots": width * tries - submitted,
            "accepted_by_position": counts,
            "accepted_per_attempt": [v / tries for v in counts],
            "accepted_fraction": sum(counts) / submitted,
            "nominal_tokens_per_attempt": total / tries,
        }
    return {
        "drafts": tries,
        "accepted_by_position": counts,
        "accepted_per_attempt": [v / tries for v in counts],
        "nominal_tokens_per_attempt": total / tries,
        "break_even_step_reduction_fraction": {
            k: sum(counts[k:]) / total for k in range(1, width)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("--dp", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--tier", type=int, required=True)
    a = p.parse_args()
    paths = [a.metrics / f"c{a.tier}_r{i}_after.txt" for i in (1, 2)]
    print(json.dumps(summarize(paths, a.dp, a.width, adaptive=a.adaptive), indent=2))
