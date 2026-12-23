# SPDX-License-Identifier: Apache-2.0
"""Compare an isolated run to its paired reference without executing generated code."""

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


def scheduler_audit(root):
    """Group scheduler observations by the frozen client's per-case cache salt."""
    path = root.parent / "audit.jsonl"
    if not path.is_file():
        raise ValueError(f"Missing scheduler audit at {path}")
    cases = {}
    last = 0
    with path.open() as stream:
        for line in stream:
            entry = json.loads(line)
            step, rows = entry.get("step"), entry.get("rows")
            if type(step) is not int or step <= last or not isinstance(rows, list) or not rows:
                raise ValueError(f"Invalid scheduler step in {path}")
            last = step
            if not all(isinstance(r, dict) for r in rows):
                raise ValueError(f"Invalid scheduler rows at step {step}")
            salt = rows[0].get("cache_salt")
            if any(r.get("cache_salt") != salt for r in rows):
                raise ValueError(f"Mixed scheduler workloads at step {step}")
            if not isinstance(salt, str) or not salt:
                continue  # Unrelated probes cannot supply evidence for a measured case.
            cases.setdefault(salt, []).append(entry)
    return cases


def validate_budget(directory, audit, requests):
    case = directory.name
    error = f"Invalid scheduler budget or coverage for {case}"
    receipt = read(directory / "scheduler_budget.json")
    measurement = read(directory / "measurement.json")
    salt = measurement.get("cache_salt")
    warm = receipt.get("request_id")
    if (measurement.get("id") != case or not isinstance(salt, str) or not salt
            or not isinstance(warm, str) or not warm
            or receipt.get("prewarm_budget") != 65536 or receipt.get("suffix_budget") != 49152):
        raise ValueError(error)
    # A salt can only qualify one case. The client receipt stops at the budget
    # switch, so only the scheduler can attest to the subsequent admissions.
    steps = audit.pop(salt, [])
    prefix = receipt.get("steps")
    if len(steps) < 3 or not isinstance(prefix, list) or len(prefix) != 2:
        raise ValueError(error)
    for i, entry in enumerate(steps[:2]):
        expected = dict(step=entry["step"], id=warm, computed=i * 65536,
                        origin=("new", "cached")[i], tokens=65536, token_budget=65536)
        row = entry["rows"][0]
        actual = dict(row, step=entry["step"], token_budget=entry.get("token_budget"))
        if len(entry["rows"]) != 1 or not isinstance(prefix[i], dict):
            raise ValueError(error)
        for record in (actual, prefix[i]):
            if any(type(record.get(k)) is not type(v) or record[k] != v for k, v in expected.items()):
                raise ValueError(error)

    progress = {}
    for entry in steps[2:]:
        if type(entry.get("token_budget")) is not int or entry["token_budget"] != 49152:
            raise ValueError(error)
        admitted = 0
        seen = set()
        for row in entry["rows"]:
            req, tokens = row.get("id"), row.get("tokens")
            if not isinstance(req, str) or not req or req == warm or req in seen:
                raise ValueError(error)
            start = progress.get(req, 131072)
            if (row.get("origin") != ("cached" if req in progress else "new")
                    or type(row.get("computed")) is not int or row["computed"] != start
                    or type(tokens) is not int or not 0 < tokens <= 147456 - start):
                raise ValueError(error)
            seen.add(req)
            progress[req] = start + tokens
            admitted += tokens
        if admitted > entry["token_budget"]:
            raise ValueError(error)
    if (len(progress) != len(requests) or any(end != 147456 for end in progress.values())
            or any((r["prompt_tokens"], r["cached_tokens"], r["completion_tokens"]) != (147456, 131072, 1)
                   for r in requests.values())):
        raise ValueError(error)


def prefill(ref, run, tolerance):
    old = indexed(read(ref / "summary.json"), "id")
    new = indexed(read(run / "summary.json"), "id")
    old_client = read(ref / "client_provenance.json")
    new_client = read(run / "client_provenance.json")
    for key in ("native_serving_sha256", "original_backend_source_sha256",
                "adapted_backend_source_sha256"):
        if old_client[key] != new_client[key]:
            raise ValueError(f"Benchmark client changed at {key}")
    old_audit, new_audit = scheduler_audit(ref), scheduler_audit(run)
    for case, row in new.items():
        if any(row[k] != old[case][k] for k in ("bs", "rate", "rows_sha256", "completed", "cache_min")):
            raise ValueError(f"Workload changed for {case}")
        before = indexed(read(ref / case / "requests.json"), "id")
        after = indexed(read(run / case / "requests.json"), "id")
        if set(before) != set(after) or len(after) != row["bs"] or row["completed"] != row["bs"]:
            raise ValueError(f"Incomplete batch for {case}")
        for key, request in after.items():
            fields = ("prompt_tokens", "cached_tokens", "completion_tokens")
            if (before[key].get("success") is not True or request.get("success") is not True
                    or any(request[k] != before[key][k] for k in fields)):
                raise ValueError(f"Unmatched request {case}/{key}")
        validate_budget(ref / case, old_audit, before)
        validate_budget(run / case, new_audit, after)
    result = compare(old, new, dict(input_throughput=1, mean_ttft_ms=-1, p95_ttft_ms=-1), tolerance)
    result["requests"] = sum(r["completed"] for r in new.values())
    result["peak_below_2s"] = max(
        (r["input_throughput"] for r in new.values() if r["mean_ttft_ms"] < 2000), default=None
    )
    return result


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_eplb(records, row, repeat):
    """Replay the shared placement history, allowing rank-local timing differences."""
    case = f'{row["concurrency"]}, repeat {repeat}'
    steps = max(len(rec["accepted_per_step"]) for rec in records)
    timings = row.get("eplb_rebalance_ms_by_step")
    initial = row.get("eplb_start_generation")
    changes = row.get("eplb_changed_layouts")
    if (not isinstance(timings, list) or bool(timings) != (repeat == 1)
            or not all(nonnegative(t) for t in timings)
            or type(initial) is not int or initial < 0
            or type(changes) is not int or not 0 <= changes <= len(timings)):
        raise ValueError(f"Placement summary inconsistent at {case}")

    histories = set()
    maxima = [0.0] * len(timings)
    for rank, rec in enumerate(records):
        placement = rec.get("decode_eplb")
        error = f"Invalid placement at {case}, rank {rank}"
        if not isinstance(placement, dict):
            raise ValueError(error)
        start = placement.get("start_map_sha256")
        end = placement.get("end_map_sha256")
        window, interval = placement.get("window"), placement.get("interval")
        events = placement.get("rebalances")
        if (placement.get("mode") != row["eplb_mode"] or not valid_hash(start) or not valid_hash(end)
                or type(rec.get("graph_steps")) is not int or rec["graph_steps"] != steps
                or type(window) is not int or type(interval) is not int or not 1 <= window <= interval
                or type(placement.get("start_generation")) is not int or placement["start_generation"] != initial
                or type(placement.get("end_generation")) is not int or placement["end_generation"] != initial + changes
                or not isinstance(events, list) or len(events) != len(timings)):
            raise ValueError(error)

        # The controller first rebalances after one window, then every interval.
        expected = range(window, steps + 1, interval) if repeat == 1 else ()
        if len(events) != len(expected):
            raise ValueError(error)
        current, generation = start, initial
        history = []
        for index, (event, step) in enumerate(zip(events, expected)):
            if not isinstance(event, dict):
                raise ValueError(error)
            digest = event.get("map_sha256")
            elapsed = event.get("rebalance_ms")
            moved = event.get("experts_moved_across_ranks")
            if (type(event.get("step")) is not int or event["step"] != step or not valid_hash(digest)
                    or type(event.get("generation")) is not int
                    or type(moved) is not int or moved < 0 or (digest == current and moved != 0)
                    or type(event.get("window_rows")) is not int or event["window_rows"] <= 0
                    or not nonnegative(elapsed) or not nonnegative(event.get("migration_ms"))
                    or event["migration_ms"] > elapsed):
                raise ValueError(error)
            # A rebalance may leave the placement unchanged.
            generation += int(digest != current)
            if event["generation"] != generation:
                raise ValueError(error)
            current = digest
            maxima[index] = max(maxima[index], elapsed)
            history.append((step, digest, generation, moved, event["window_rows"]))
        if current != end or generation != placement["end_generation"]:
            raise ValueError(error)
        histories.add((window, interval, start, end, tuple(history)))
    if len(histories) != 1:
        raise ValueError(f"Inconsistent expert placement history across ranks at {case}")
    if maxima != timings:
        raise ValueError(f"Inconsistent rebalance timings at {case}")
    window, interval, start, end, _ = histories.pop()
    return (window, interval, initial, start), (window, interval, initial + changes, end)


def decode_pass(directory, base, repeat):
    bs = base["concurrency"]
    mode = "dynamic" if repeat == 1 else "frozen"
    row = read(directory / "summary.json")
    expected = dict(concurrency=bs, repeat=repeat, output_len=base["output_len"])
    if (any(type(row.get(k)) is not int or row[k] != v for k, v in expected.items())
            or type(row.get("completed")) is not int or row["completed"] != bs
            or row.get("eplb_mode") != mode or row.get("input_len", base["input_len"]) != base["input_len"]):
        raise ValueError(f"Expected a complete {mode} pass at {bs}, repeat {repeat}")
    hashes, records = [], []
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
        records.append(rec)
    if hashes != base.get("schedule_sha256"):
        raise ValueError(f"Acceptance schedule changed at {bs}, repeat {repeat}")
    return row, validate_eplb(records, row, repeat)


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


def generation_batch(path, total):
    matrix = read(path)
    if not isinstance(matrix, dict) or len(matrix) != 1:
        raise ValueError("Expected one HumanEval generation batch size")
    label, case = next(iter(matrix.items()))
    if (not isinstance(case, dict) or type(case.get("case")) is not int
            or label != str(case["case"]) or type(case.get("completed")) is not int
            or case["completed"] != total):
        raise ValueError("Invalid HumanEval generation batch size or count")
    return case["case"]


# Source digest of EvalScope 1.9.1 HumanevalAdapter._postprocess in the CPU judge.
EXTRACTOR_SHA = "0f8804e68e20aa550f90ea2ce15e29cb73806a89dd099d66fb24c90f827b1e1c"


def validate_completions(run, summary, samples):
    """Reproduce the pinned text extraction without executing any model output."""
    if summary["evalscope"] != "1.9.1" or summary["extractor_sha"] != EXTRACTOR_SHA:
        raise ValueError("Unsupported HumanEval code extractor")
    rendered = indexed(read(run.parent / "rendered.json")["rows"], "task_id")
    if rendered.keys() != samples.keys():
        raise ValueError("Incomplete HumanEval rendered answers")
    for task, sample in samples.items():
        if summary["thinking_mode"] == "enabled" and sample["finish_reason"] != rendered[task]["finish_reason"]:
            raise ValueError(f"HumanEval score does not match generation for {task}")
        content = rendered[task]["message"]["content"]
        if content is None:
            content = ""  # The judge receives no final answer for some truncated generations.
        if not isinstance(content, str):
            raise ValueError(f"Invalid HumanEval completion for {task}")
        block = re.search(r"```\w*\n(.*?)```", content, re.DOTALL)
        expected = block.group(1) if block else content
        if sample.get("completion") != expected or (sample["result"]["passed"] and not expected.strip()):
            raise ValueError(f"Invalid HumanEval completion for {task}")
    return rendered


def quality_batch(ref, base, summary, run, rendered, batch_size):
    """Pair the requested Decode batch with the actual per-rank generation waves."""
    keys = ("batch_size", "bs", "concurrency")
    labels = [row[key] for row in (base, summary) for key in keys if key in row]
    if batch_size is None:
        batch_size = next((base[k] for k in keys if k in base), None)
    # The archived run has a matrix. Exported legacy scores need an
    # independent expected batch, never inferred from the candidate.
    archived = ref.parent.parent / "matrix_second.json"
    if ref.parent.name == "score" and ref.name == "summary.json" and archived.is_file():
        original = generation_batch(archived, len(rendered))
        labels.append(original)
        if batch_size is None:
            batch_size = original
    named = re.fullmatch(r"score(80|128)\.json", ref.name)
    if named:
        labels.append(int(named[1]))
    if (type(batch_size) is not int or batch_size not in (80, 128)
            or any(type(x) is not int or x != batch_size for x in labels)):
        raise ValueError("Missing or inconsistent HumanEval reference batch size (use --batch-size)")

    root = run.parent
    if generation_batch(root / "matrix_second.json", len(rendered)) != batch_size:
        raise ValueError("HumanEval generation batch size differs from reference")
    generated = indexed(read(root / "generated.json"), "task_id")
    if generated.keys() != rendered.keys():
        raise ValueError("Incomplete HumanEval generation records")
    for task, answer in rendered.items():
        output = generated[task]
        if (output["finish_reason"] != answer["finish_reason"]
                or not 0 < len(output["output_ids"]) == answer["completion_tokens"] <= 16384):
            raise ValueError(f"HumanEval score does not match generation for {task}")

    ids = [f"HumanEval/{i}" for i in range(len(rendered))]
    files = set(root.glob("rank*.wave*.partial.json"))
    waves = []
    for wave, offset in enumerate(range(0, len(ids), batch_size)):
        tasks = ids[offset:offset + batch_size]
        for rank in range(8):
            path = root / f"rank{rank}.wave{wave}.partial.json"
            if path not in files or read(path).get("completed") != [generated[k] for k in tasks[rank::8]]:
                raise ValueError(f"Invalid HumanEval batch at wave {wave}, rank {rank}")
            files.remove(path)
        waves.append(len(tasks))
    if files:
        raise ValueError("Unexpected HumanEval generation waves")
    return batch_size, waves


def quality(ref, run, batch_size=None):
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

    rendered = validate_completions(run, summary, samples)
    batch = {}
    if summary["thinking_mode"] == "enabled":
        size, waves = quality_batch(ref, base, summary, run, rendered, batch_size)
        batch = dict(batch_size=size, waves=waves)
    elif batch_size is not None:
        raise ValueError("--batch-size is only for Decode HumanEval")
    return dict(**batch, total=len(samples), passed=summary["passed"], mode=summary["thinking_mode"],
                reasoning_present=summary["reasoning_present"],
                regressions=ordered(failures - previous), improved=ordered(previous - failures),
                still_failing=ordered(previous & failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prefill", "decode", "quality"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, choices=(80, 128),
                        help="Expected Decode HumanEval batch for a legacy reference score")
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 if any performance case or the HumanEval gate fails")
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("Expected a tolerance in [0, 1)")
    if args.mode == "quality":
        report = quality(args.reference, args.run, args.batch_size)
    else:
        if args.batch_size is not None:
            parser.error("--batch-size is only for Decode HumanEval")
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
