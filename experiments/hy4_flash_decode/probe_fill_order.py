# SPDX-License-Identifier: Apache-2.0
"""Check same-service KV replay following serial and concurrent cold fills."""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from audit_cache_history import diff
from check_reuse import delta, snapshot
from compare_tokens import sample


def summarize(groups):
    result = []
    for i in range(3):
        line = {"case": i}
        base = groups[0][i]["replay"]
        for tag, group in zip(("serial", "forward", "reverse"), groups, strict=True):
            x = group[i]
            if (
                x["fill"]["prompt_sha256"] != base["prompt_sha256"]
                or x["fill"]["prompt_tokens"] != base["prompt_tokens"]
            ):
                raise ValueError("Different fill input")
            first = diff(base, x["replay"])
            again = diff(x["replay"], x["repeat"])
            line[tag] = {
                "first_diff_one_based": None if first is None else 1 + first,
                "repeat_diff_one_based": None if again is None else 1 + again,
                "hot_pc": x["pc"],
                "fill_first_token_matches_replay": x["fill"]["tokens"][0]
                == x["replay"]["tokens"][0],
                "top_two_margin_at_first_token": x["replay"]["scores"][0]["margin"],
                "fill_start_offset_s": x["start"],
                "fill_end_offset_s": x["end"],
            }
        result.append(line)
    return result


def run(a):
    with a.data.open() as f:
        prompts = [json.loads(s)["prompt"] for s in islice(f, 3)]
    if len(set(prompts)) != 3:
        raise ValueError("Need three distinct prompts")
    a.out.mkdir(parents=True, exist_ok=False)
    groups = []
    for tag, order in [
        ("serial", [0, 1, 2]),
        ("forward", [0, 1, 2]),
        ("reverse", [2, 1, 0]),
    ]:
        rows = [{} for _ in range(3)]
        salts = [uuid.uuid4().hex for _ in rows]

        def snap(stem, tag=tag):
            return snapshot(a.port, a.out / (tag + "_" + stem + ".txt"))

        def get(i, n, salts=salts):
            return sample(a.port, a.model, prompts[i], n, True, cache_salt=salts[i])

        before = snap("start")
        start = time.monotonic()

        def fill(i, rows=rows, start=start, get=get):
            rows[i]["start"] = time.monotonic() - start
            rows[i]["fill"] = get(i, 1)
            rows[i]["end"] = time.monotonic() - start

        with ThreadPoolExecutor(max_workers=1 if tag == "serial" else 3) as pool:
            futures = []
            for i in order:
                futures.append(pool.submit(fill, i))
                time.sleep(0.15)
            for f in futures:
                f.result()
        after = snap("end")
        delta(before, after, sum(r["fill"]["prompt_tokens"] for r in rows), True)
        if tag != "serial" and max(r["start"] for r in rows) >= min(
            r["end"] for r in rows
        ):
            raise ValueError("Requests did not overlap at client")
        print(tag, "cold fill verified", flush=True)
        for i, r in enumerate(rows):
            r["pc"] = []
            for label in ("replay", "repeat"):
                before = snap(f"{i}_{label}_before")
                r[label] = get(i, 32)
                after = snap(f"{i}_{label}_after")
                r["pc"].append(delta(before, after, r[label]["prompt_tokens"], False))
                if any(s["chosen_gap"] != 0 for s in r[label]["scores"]):
                    raise ValueError("Not greedy")
        groups.append(rows)
        (a.out / (tag + ".json")).write_text(json.dumps(rows))
    result = summarize(groups)
    (a.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return int(
        any(
            r[tag]["first_diff_one_based"]
            or r[tag]["repeat_diff_one_based"]
            or not r[tag]["fill_first_token_matches_replay"]
            for r in result
            for tag in ("serial", "forward", "reverse")
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", default="hy4-flash-int4-w4a8")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    raise SystemExit(run(p.parse_args()))
