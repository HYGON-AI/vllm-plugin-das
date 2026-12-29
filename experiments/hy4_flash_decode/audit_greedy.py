# SPDX-License-Identifier: Apache-2.0
"""Separate same-server greedy repeatability from agreement with a reference."""

import argparse
import json
import math
from pathlib import Path

from compare_tokens import compare


def analyze(control, runs):
    if len(runs) != 4:
        raise ValueError("Need two plain and two scored repeats")
    n = len(control["tokens"])
    if n < 1 or any(len(row["tokens"]) != n for row in runs):
        raise ValueError("Token lengths disagree")
    all_rows = [control, *runs]
    diffs = compare(all_rows)[1:]
    repeat = compare(runs)[1:]
    pos = next((i for i in range(n) if len({r["tokens"][i] for r in runs}) > 1), None)
    for row in [control, *runs[2:]]:
        scores = row["scores"]
        if len(scores) != n or not all(
            math.isfinite(s[k]) and s[k] >= 0
            for s in scores
            for k in ("chosen_gap", "margin")
        ):
            raise ValueError("Invalid greedy score array")
    return {
        "repeat_match": all(j is None for j in repeat),
        "reference_match": all(j is None for j in diffs),
        "first_repeat_diff": pos,
        "first_reference_diff": diffs,
        "reference_margin_at_diff": [
            control["scores"][i]["margin"] if i is not None else None for i in diffs
        ],
        "repeat_margins_at_diff": [r["scores"][pos]["margin"] for r in runs[2:]]
        if pos is not None
        else None,
        "max_chosen_gap": max(s["chosen_gap"] for r in runs[2:] for s in r["scores"]),
    }


def audit(reference, plain, scored):
    report = []
    for case in range(3):

        def load(path, rep, case=case):
            (file,) = path.glob(f"prompt{case}_*_{rep}.json")
            return json.loads(file.read_text())

        ref = load(reference, 0)
        if compare([ref, load(reference, 1)])[1] is not None:
            raise ValueError("Unstable reference")
        report.append(
            analyze(
                ref, [load(path, rep) for path in (plain, scored) for rep in range(2)]
            )
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("reference", "plain", "scored"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    rows = audit(a.reference, a.plain, a.scored)
    print(json.dumps(rows, indent=2))
    raise SystemExit(
        int(
            any(
                not row["repeat_match"]
                or not row["reference_match"]
                or row["max_chosen_gap"] > 0
                for row in rows
            )
        )
    )
