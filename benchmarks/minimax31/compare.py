# SPDX-License-Identifier: Apache-2.0
"""Compare an isolated run to its paired reference without reading model text."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def indexed(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows) or not result:
        raise ValueError("Expected unique non-empty measurements")
    return result


def compare(reference, actual, metrics, tolerance):
    if set(reference) != set(actual):
        raise ValueError("Missing or unexpected workloads")
    rows = []
    for key, base in reference.items():
        cur = actual[key]
        score = {}
        for metric, sign in metrics.items():
            if not all(math.isfinite(x) and x > 0 for x in (base[metric], cur[metric])):
                raise ValueError(f"Invalid {metric} in {key}")
            ratio = cur[metric] / base[metric]
            score[metric] = dict(reference=base[metric], actual=cur[metric],
                                 change=ratio - 1, passed=ratio * sign >= sign - tolerance)
        rows.append(dict(case=key, passed=all(v["passed"] for v in score.values()), scores=score))
    return dict(cases=len(rows), passed=sum(r["passed"] for r in rows), rows=rows)


def prefill(ref, run, tolerance):
    old = indexed(read(ref / "summary.json"), "id")
    new = indexed(read(run / "summary.json"), "id")
    old_client = read(ref / "client_provenance.json")
    new_client = read(run / "client_provenance.json")
    for key in ("native_serving_sha256", "original_backend_source_sha256",
                "adapted_backend_source_sha256"):
        if old_client[key] != new_client[key]:
            raise ValueError(f"Benchmark client changed at {key}")
    for case, row in new.items():
        if any(row[k] != old[case][k] for k in ("bs", "rate", "rows_sha256", "completed", "cache_min")):
            raise ValueError(f"Workload changed for {case}")
        before = indexed(read(ref / case / "requests.json"), "id")
        after = indexed(read(run / case / "requests.json"), "id")
        if set(before) != set(after) or len(after) != row["bs"] or row["completed"] != row["bs"]:
            raise ValueError(f"Incomplete batch for {case}")
        for key, request in after.items():
            fields = ("prompt_tokens", "cached_tokens", "completion_tokens")
            if not request["success"] or any(request[k] != before[key][k] for k in fields):
                raise ValueError(f"Unmatched request {case}/{key}")
        receipt = read(run / case / "scheduler_budget.json")
        prefix = receipt["prewarm_budget"]
        observed = [(s["computed"], s["tokens"], s["token_budget"]) for s in receipt["steps"]]
        if (prefix, receipt["suffix_budget"]) != (65536, 49152) or observed != [
            (0, prefix, prefix), (prefix, prefix, prefix)
        ]:
            raise ValueError(f"Admission budget changed for {case}")
    result = compare(old, new, dict(input_throughput=1, mean_ttft_ms=-1, p95_ttft_ms=-1), tolerance)
    result["requests"] = sum(r["completed"] for r in new.values())
    result["peak_below_2s"] = max(
        (r["input_throughput"] for r in new.values() if r["mean_ttft_ms"] < 2000), default=None
    )
    return result


def decode_pass(directory, base, repeat):
    bs = base["concurrency"]
    mode = "dynamic" if repeat == 1 else "frozen"
    row = read(directory / "summary.json")
    expected = dict(concurrency=bs, repeat=repeat, output_len=base["output_len"])
    if (any(row.get(k) != v for k, v in expected.items()) or row.get("completed") != bs
            or row.get("eplb_mode") != mode or row.get("input_len", base["input_len"]) != base["input_len"]):
        raise ValueError(f"Expected a complete {mode} pass at {bs}, repeat {repeat}")
    timings = row["eplb_rebalance_ms_by_step"]
    if (not isinstance(timings, list) or bool(timings) != (repeat == 1)
            or (repeat == 2 and row["eplb_changed_layouts"] != 0)):
        raise ValueError(f"Placement changed unexpectedly at {bs}, repeat {repeat}")

    hashes, layouts = [], set()
    for rank in range(8):
        rec = read(directory / f"rank{rank}.json")
        workload = dict(expected, rank=rank, requests_per_rank=bs // 8, input_len=base["input_len"])
        schedule = rec.get("accepted_per_step")
        if (any(type(rec.get(k)) is not int or rec[k] != v for k, v in workload.items())
                or rec.get("strict_target_and_draft_ipc") is not True
                or not isinstance(schedule, list) or not schedule
                or any(type(n) is not int or not 1 <= n <= 8 for n in schedule)
                or sum(schedule) != base["output_len"]):
            raise ValueError(f"Invalid workload at {bs}, repeat {repeat}, rank {rank}")
        hashes.append(hashlib.sha256(json.dumps(schedule).encode()).hexdigest())
        placement = rec["decode_eplb"]
        start, end = placement["start_map_sha256"], placement["end_map_sha256"]
        if (placement.get("mode") != mode or not isinstance(placement.get("rebalances"), list)
                or len(placement["rebalances"]) != len(timings)
                or (repeat == 2 and start != end)
                or not all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in (start, end))):
            raise ValueError(f"Invalid placement at {bs}, repeat {repeat}, rank {rank}")
        layouts.add((start, end))
    if len(layouts) != 1:
        raise ValueError(f"Inconsistent expert layout across ranks at {bs}, repeat {repeat}")
    if hashes != base.get("schedule_sha256"):
        raise ValueError(f"Acceptance schedule changed at {bs}, repeat {repeat}")
    return row, layouts.pop()


def decode(ref, run, tolerance):
    old = indexed(read(ref), "concurrency")
    new = {}
    for bs, base in old.items():
        if (any(type(base[k]) is not int or base[k] <= 0 for k in ("concurrency", "input_len", "output_len"))
                or bs % 8):
            raise ValueError("Expected a positive workload distributed across eight ranks")
        case = run / f"c{bs}"
        if not case.exists():
            case = run / f"bs{bs}" / case.name
        _, (_, learned) = decode_pass(case / "repeat1", base, 1)
        new[bs], (frozen, _) = decode_pass(case / "repeat2", base, 2)
        if learned != frozen:
            raise ValueError(f"Placement changed between passes at {bs}")
    return compare(old, new, dict(full_batch_output_tps=1, mean_tpot_ms=-1), tolerance)


def quality(ref, run):
    base = read(ref)
    summary = read(run / "summary.json")
    for key in ("total", "thinking_mode", "evalscope", "evaluator_sha", "extractor_sha", "parser_sha"):
        if base[key] != summary[key]:
            raise ValueError(f"Unpaired HumanEval run at {key}")
    samples = indexed([json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()],
                      "task_id")
    if len(samples) != summary["total"] or summary["completed"] != len(samples):
        raise ValueError("Incomplete HumanEval run")
    if set(samples) != {f"HumanEval/{i}" for i in range(summary["total"])}:
        raise ValueError("Unexpected HumanEval task set")
    for task, sample in samples.items():
        result = sample["result"]
        if result["task_id"] != task or type(result["passed"]) is not bool:
            raise ValueError(f"Invalid verdict for {task}")
    previous = set(base["failed_ids"])
    if base["completed"] != len(samples) or base["passed"] != len(samples) - len(previous):
        raise ValueError("Inconsistent reference verdicts")
    failures = {k for k, v in samples.items() if not v["result"]["passed"]}
    if (not previous.issubset(samples) or failures != set(summary["failed_ids"])
            or len(samples) - len(failures) != summary["passed"]):
        raise ValueError("Inconsistent scoring receipts")
    def ordered(task_ids):
        return sorted(task_ids, key=lambda key: int(key.split("/")[-1]))

    return dict(total=len(samples), passed=summary["passed"], mode=summary["thinking_mode"],
                reasoning_present=summary["reasoning_present"],
                regressions=ordered(failures - previous), improved=ordered(previous - failures),
                still_failing=ordered(previous & failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prefill", "decode", "quality"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 if any performance case or the HumanEval gate fails")
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("Expected a tolerance in [0, 1)")
    if args.mode == "quality":
        report = quality(args.reference, args.run)
    else:
        evaluate = prefill if args.mode == "prefill" else decode
        report = evaluate(args.reference, args.run, args.tolerance)
    if args.strict:
        if args.mode == "quality":
            # Reject partial suites even if the reference is also a subset.
            total, required = {"enabled": (164, 156), "disabled": (32, 32)}.get(
                report["mode"], (None, None)
            )
            if total != report["total"]:
                parser.error("Strict quality requires 164 thinking or 32 non-thinking tasks")
        else:
            required = report["cases"]
        report.update(required=required, qualified=report["passed"] >= required)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.strict and not report["qualified"]:
        raise SystemExit(1)
