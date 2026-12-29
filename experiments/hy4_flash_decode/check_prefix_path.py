# SPDX-License-Identifier: Apache-2.0
"""Check long greedy continuations with cold, shared and full-prefix hits."""

import argparse
import json
import uuid
from itertools import islice
from pathlib import Path

from audit import names
from check_reuse import snapshot
from compare_tokens import compare, sample


def ratio(a, b, expected):
    hit, q, preempt = (b[0, k] - a[0, k] for k in names[:3])
    if q != expected or preempt != 0 or not 0 <= hit <= q or q <= 0:
        raise ValueError((q, expected, preempt, hit))
    return hit / q


def state(pc):
    if not 0 <= pc <= 1:
        raise ValueError("Invalid prefix ratio")
    return "cold" if pc == 0 else ("partial" if pc < 0.999 else "full")


def run(a):
    with a.data.open() as src:
        prompts = [json.loads(row)["prompt"] for row in islice(src, 3)]
    if len(prompts) != 3 or len(set(prompts)) != 3:
        raise ValueError("Expected three distinct inputs")
    a.out.mkdir()
    rows = []
    for group, order in enumerate(((0, 1, 2), (2, 1, 0))):
        salt = uuid.uuid4().hex
        for step, i in enumerate(order):
            ref = json.loads((a.cold / f"p{i}_g0_r0.json").read_text())
            first = None
            for repeat in (0, 1):
                stem = f"g{group}_p{i}_r{repeat}"
                mode = "full" if repeat else ("partial" if step else "cold")
                before = snapshot(a.port, a.out / (stem + "_before.txt"))
                current = sample(a.port, a.model, prompts[i], 32, True, cache_salt=salt)
                after = snapshot(a.port, a.out / (stem + "_after.txt"))
                (a.out / (stem + ".json")).write_text(json.dumps(current))
                pc = ratio(before, after, current["prompt_tokens"])
                if first is None:
                    first = current
                d = compare([ref, first, current])
                item = {
                    "order": order,
                    "case": i,
                    "expected": mode,
                    "observed": state(pc),
                    "pc": pc,
                    "first_diff_vs_cold_zero_based": d[2],
                    "first_diff_vs_initial_zero_based": compare([first, current])[1],
                    "max_chosen_gap": max(v["chosen_gap"] for v in current["scores"]),
                }
                print(item, flush=True)
                rows.append(item)
                (a.out / "summary.json").write_text(json.dumps(rows, indent=2))
    return int(
        any(
            r["expected"] != r["observed"]
            or r["first_diff_vs_cold_zero_based"] is not None
            or r["max_chosen_gap"] > 0
            for r in rows
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default="hy4-flash-int4-w4a8")
    for k in ("data", "out", "cold"):
        p.add_argument("--" + k, type=Path, required=True)
    raise SystemExit(run(p.parse_args()))
