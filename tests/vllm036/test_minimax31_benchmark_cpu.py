# SPDX-License-Identifier: Apache-2.0
"""Validate the benchmark's workload, metric direction and per-task verdicts."""

import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


BENCH = Path(__file__).resolve().parents[2] / "benchmarks/minimax31"
api = runpy.run_path(str(BENCH / "compare.py"))


def compare_cli(mode, ref, *options, run=None, code=0):
    result = subprocess.run(
        [sys.executable, "-S", str(BENCH / "compare.py"), mode, str(ref), str(run or ref.parent), *options],
        capture_output=True, text=True,
    )
    assert result.returncode == code, result.stderr
    return json.loads(result.stdout)


@pytest.fixture
def decode_run(tmp_path):
    ref = tmp_path / "baseline.json"
    base = dict(concurrency=8, input_len=64, output_len=8, full_batch_output_tps=100,
                mean_tpot_ms=10, schedule_sha256=[hashlib.sha256(b"[4, 4]").hexdigest()] * 8)
    ref.write_text(json.dumps([base]))
    first = tmp_path / "c8/repeat1"
    last = first.parent / "repeat2"
    first.mkdir(parents=True)
    last.mkdir()
    row = dict(base, repeat=2, completed=8, eplb_mode="frozen", eplb_changed_layouts=0, eplb_start_generation=1,
               eplb_rebalance_ms_by_step=[], output_tps=50)
    for i in range(8):
        layout = dict(mode="frozen", window=1, interval=1, start_generation=1, end_generation=1,
                      start_map_sha256="a" * 64, end_map_sha256="a" * 64, rebalances=[])
        rank = dict(rank=i, graph_steps=2, concurrency=8, requests_per_rank=1, repeat=2, output_len=8,
                    strict_target_and_draft_ipc=True, input_len=64,
                    accepted_per_step=[4, 4], decode_eplb=layout)
        (last / f"rank{i}.json").write_text(json.dumps(rank))
        rank["repeat"] = 1
        layout.update(mode="dynamic", start_generation=0, start_map_sha256="c" * 64)
        event = dict(step=1, generation=1, map_sha256="a" * 64, experts_moved_across_ranks=2,
                     window_rows=1024, migration_ms=0.25, rebalance_ms=1.0)
        # The second rebalance keeps the learned placement.
        layout["rebalances"] = [event, dict(event, step=2, experts_moved_across_ranks=0)]
        (first / f"rank{i}.json").write_text(json.dumps(rank))
    initial = dict(row, repeat=1, eplb_mode="dynamic", eplb_start_generation=0,
                   eplb_changed_layouts=1, eplb_rebalance_ms_by_step=[1, 1])
    (first / "summary.json").write_text(json.dumps(initial))
    summary = last / "summary.json"
    summary.write_text(json.dumps(row))
    return ref, summary


def test_decode_uses_full_batch(tmp_path, decode_run):
    ref, summary = decode_run
    row = api["read"](summary)
    assert api["decode"](ref, tmp_path, 0.05)["passed"] == 1
    assert compare_cli("decode", ref, "--strict")["qualified"]
    row["mean_tpot_ms"] = 10.51
    summary.write_text(json.dumps(row))
    assert api["decode"](ref, tmp_path, 0.05)["passed"] == 0
    assert "qualified" not in compare_cli("decode", ref)
    assert not compare_cli("decode", ref, "--strict", code=1)["qualified"]
    assert compare_cli("decode", ref, "--strict", "--tolerance", "0.06")["qualified"]
    row["eplb_changed_layouts"] = 1
    summary.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Placement"):
        api["decode"](ref, tmp_path, 0.05)


def test_decode_rejects_rank_local_placement(tmp_path, decode_run):
    ref, summary = decode_run
    for repeat in ("repeat1", "repeat2"):
        path = summary.parents[1] / repeat / "rank7.json"
        record = api["read"](path)
        placement = record["decode_eplb"]
        placement["end_map_sha256"] = "b" * 64
        if repeat == "repeat2":
            placement["start_map_sha256"] = "b" * 64
        for event in placement["rebalances"]:
            event["map_sha256"] = "b" * 64
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="across ranks"):
        api["decode"](ref, tmp_path, 0.05)


@pytest.mark.parametrize("missing", [True, False])
def test_decode_requires_fixed_schedule(tmp_path, decode_run, missing):
    ref, summary = decode_run
    if missing:
        base = api["read"](ref)
        del base[0]["schedule_sha256"]
        ref.write_text(json.dumps(base))
    else:
        path = summary.parent / "rank1.json"
        rank = api["read"](path)
        rank["accepted_per_step"] = [3, 5]
        path.write_text(json.dumps(rank))
    with pytest.raises(ValueError, match="schedule"):
        api["decode"](ref, tmp_path, 0.05)


@pytest.fixture
def prefill_runs(tmp_path):
    ref = tmp_path / "reference/measurement"
    run = tmp_path / "run/measurement"
    row = dict(id="case", bs=1, completed=1, rate=1, rows_sha256="a", cache_min=131072,
               input_throughput=100, mean_ttft_ms=100, p95_ttft_ms=100)
    client = dict(native_serving_sha256="a", original_backend_source_sha256="b",
                  adapted_backend_source_sha256="c")
    req = dict(id=0, prompt_tokens=147456, cached_tokens=131072, completion_tokens=1,
               success=True)
    for root in (ref, run):
        case = root / "case"
        case.mkdir(parents=True)
        (root / "summary.json").write_text(json.dumps([row]))
        (root / "client_provenance.json").write_text(json.dumps(client))
        (case / "requests.json").write_text(json.dumps([req]))
        salt = root.parent.name
        (case / "measurement.json").write_text(json.dumps(dict(id="case", cache_salt=salt)))
        warm = "pfwarm-" + "a" * 32
        steps = []
        prefix = []
        for i, (req_id, computed, tokens) in enumerate([
            (warm, 0, 65536), (warm, 65536, 65536),
            ("timed", 131072, 4096), ("timed", 135168, 12288),
        ]):
            item = dict(id=req_id, computed=computed, tokens=tokens, cache_salt=salt,
                        origin="new" if i % 2 == 0 else "cached")
            step = dict(step=i + 1, token_budget=65536 if i < 2 else 49152)
            steps.append(dict(step, rows=[item]))
            if i < 2:
                prefix.append(dict(item, **step))
        (root.parent / "audit.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
        budget = dict(request_id=warm, prewarm_budget=65536, suffix_budget=49152, steps=prefix)
        (case / "scheduler_budget.json").write_text(json.dumps(budget))
    return ref, run


def test_strict_prefill_checks_all_metrics(prefill_runs):
    ref, run = prefill_runs
    row, = api["read"](ref / "summary.json")
    for throughput, p95, code in [(95, 105, 0), (94, 105, 1), (95, 106, 1)]:
        actual = dict(row, input_throughput=throughput, p95_ttft_ms=p95)
        (run / "summary.json").write_text(json.dumps([actual]))
        report = compare_cli("prefill", ref, "--strict", run=run, code=code)
        assert report["qualified"] == (code == 0)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("change", [
    "missing", "prefix_only", "first_budget", "later_budget", "incomplete",
    "wrong_case", "duplicate", "gap", "extra_request", "over_budget",
])
def test_prefill_requires_actual_suffix_budget(prefill_runs, side, change):
    path = prefill_runs[side].parent / "audit.jsonl"
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    last = steps[-1]["rows"][0]
    if change == "missing":
        path.unlink()
    elif change == "prefix_only":
        steps = steps[:2]
    elif change == "first_budget":
        steps[2]["token_budget"] = 65536
    elif change == "later_budget":
        steps[-1]["token_budget"] = 65536
    elif change == "incomplete":
        last["tokens"] -= 1
    elif change == "wrong_case":
        last["cache_salt"] = "other"
    elif change == "duplicate":
        steps.append(steps[-1])
    elif change == "gap":
        last["computed"] -= 1
    elif change == "extra_request":
        steps[-1]["rows"].append(dict(last, id="other", origin="new", computed=131072, tokens=16384))
    elif change == "over_budget":
        steps[-1]["rows"].extend(dict(last, id=str(i), origin="new", computed=131072, tokens=16384)
                                 for i in range(3))
    if path.exists():
        path.write_text("".join(json.dumps(s) + "\n" for s in steps))
    with pytest.raises(ValueError, match="scheduler"):
        api["prefill"](*prefill_runs, 0.05)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("status", [False, 1, "true", None])
def test_prefill_requires_success_on_both_sides(prefill_runs, side, status):
    path = prefill_runs[side] / "case/requests.json"
    request, = api["read"](path)
    if status is None:
        del request["success"]
    else:
        request["success"] = status
    path.write_text(json.dumps([request]))
    with pytest.raises(ValueError, match="Unmatched request"):
        api["prefill"](*prefill_runs, 0.05)


def test_scheduler_records_timed_requests(prefill_runs, monkeypatch):
    """Round-trip the scheduler writer, including mixed new/cached suffix work."""
    from types import SimpleNamespace

    class Scheduler:
        max_num_scheduled_tokens = 65536

        def schedule(self, new, cached):
            self.requests = {k: SimpleNamespace(cache_salt="run") for k in (*new, *cached)}
            return SimpleNamespace(
                num_scheduled_tokens={k: v[1] for k, v in {**new, **cached}.items()},
                scheduled_new_reqs=[SimpleNamespace(req_id=k, num_computed_tokens=v[0])
                                    for k, v in new.items()],
                scheduled_cached_reqs=SimpleNamespace(req_ids=list(cached),
                                                       num_computed_tokens=[v[0] for v in cached.values()]),
            )

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.async_scheduler",
                        SimpleNamespace(AsyncScheduler=Scheduler))
    _, run = prefill_runs
    log = run.parent / "audit.jsonl"
    log.unlink()
    monkeypatch.setenv("MINIMAX_PREFILL_SCHEDULE_AUDIT", str(log))
    scheduler = runpy.run_path(str(BENCH / "prefill_schedule_audit.py"))["PrefillAuditAsyncScheduler"]()
    warm = "cmpl-pfwarm-" + "a" * 32 + "-0"
    scheduler.schedule({warm: (0, 65536)}, {})
    scheduler.schedule({}, {warm: (65536, 65536)})
    scheduler.budget.write_text("49152")
    scheduler.schedule({"a": (131072, 4096)}, {})
    scheduler.schedule({"b": (131072, 16384)}, {"a": (135168, 12288)})
    requests = api["read"](run / "case/requests.json")
    api["validate_budget"](run / "case", api["scheduler_audit"](run), {0: requests[0], 1: requests[0]})


def test_equal_score_can_hide_regressions(tmp_path):
    ref, run = quality_run(tmp_path, None, 1)
    base = api["read"](run / "summary.json")
    base["failed_ids"][0] = "HumanEval/0"
    ref.write_text(json.dumps(base))
    samples = run / "samples.jsonl"
    rows = samples.read_text().splitlines()
    result = api["quality"](ref, run)
    assert result["regressions"] == ["HumanEval/1"]
    assert result["improved"] == ["HumanEval/0"]
    assert result["still_failing"] == [f"HumanEval/{i}" for i in range(2, 32)]
    samples.write_text("\n".join(rows + rows[:1]))
    with pytest.raises(ValueError, match="unique"):
        api["quality"](ref, run)


def generation_receipts(root, bs, tasks):
    matrix = {str(bs): dict(case=bs, completed=len(tasks))}
    (root / "matrix_second.json").write_text(json.dumps(matrix))
    rows = [dict(task_id=t, output_ids=[i], finish_reason="stop") for i, t in enumerate(tasks)]
    (root / "generated.json").write_text(json.dumps(rows))
    for wave, start in enumerate(range(0, len(tasks), bs)):
        for rank in range(8):
            partial = dict(completed=rows[start:start + bs][rank::8])
            (root / f"rank{rank}.wave{wave}.partial.json").write_text(json.dumps(partial))


def quality_run(tmp_path, bs, passed):
    mode, total = ("enabled", 164) if bs else ("disabled", 32)
    ref = tmp_path / "reference.json"
    run = tmp_path / "score"
    run.mkdir(exist_ok=True)
    base = dict(total=total, completed=total, passed=total, failed_ids=[], thinking_mode=mode,
                reasoning_present=total if mode == "enabled" else 0, evalscope="1.9.1",
                evaluator_sha="a", extractor_sha=api["EXTRACTOR_SHA"], parser_sha=None)
    ref.write_text(json.dumps(base))
    tasks = [f"HumanEval/{i}" for i in range(total)]
    rendered = [dict(task_id=t, finish_reason="stop", completion_tokens=1,
                     message=dict(content=t)) for t in tasks]
    (tmp_path / "rendered.json").write_text(json.dumps(dict(rows=rendered)))
    if bs:
        generation_receipts(tmp_path, bs, tasks)
    summary = dict(base, passed=passed, failed_ids=tasks[passed:])
    (run / "summary.json").write_text(json.dumps(summary))
    (run / "samples.jsonl").write_text("\n".join(
        json.dumps(dict(task_id=t, completion=t, finish_reason="stop",
                        result=dict(task_id=t, passed=i < passed))) for i, t in enumerate(tasks)
    ))
    return ref, run


@pytest.mark.parametrize("bs,waves", [(80, [80, 80, 4]), (128, [128, 36]), (None, None)])
def test_strict_quality(tmp_path, bs, waves):
    required = 156 if bs else 32
    options = ["--batch-size", str(bs)] if bs else []
    for passed, code in [(required - 1, 1), (required, 0)]:
        ref, run = quality_run(tmp_path, bs, passed)
        assert compare_cli("quality", ref, *options, run=run)["passed"] == passed
        report = compare_cli("quality", ref, "--strict", *options, run=run, code=code)
        assert report["required"] == required
        assert report["qualified"] == (code == 0)
        if bs:
            assert report["batch_size"] == bs and report["waves"] == waves


@pytest.mark.parametrize("bs,other", [(80, 128), (128, 80)])
def test_quality_rejects_mismatched_batches(tmp_path, bs, other):
    total = 164
    ref, run = quality_run(tmp_path, bs, total)
    base = api["read"](ref)
    summary = api["read"](run / "summary.json")
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](ref, run)
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](ref, run, other)
    assert api["quality"](run / "summary.json", run)["batch_size"] == bs
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](run / "summary.json", run, other)
    wrong_ref = tmp_path / f"score{other}.json"
    wrong_ref.write_text(json.dumps(base))
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](wrong_ref, run, bs)
    ref.write_text(json.dumps(dict(base, batch_size=bs)))
    assert api["quality"](ref, run)["batch_size"] == bs
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](ref, run, other)
    (run / "summary.json").write_text(json.dumps(dict(summary, bs=other)))
    with pytest.raises(ValueError, match="batch size"):
        api["quality"](ref, run)
    (run / "summary.json").write_text(json.dumps(summary))
    # Even a relabelled matrix cannot hide the wrong per-rank wave size.
    ref.write_text(json.dumps(dict(base, batch_size=other)))
    (tmp_path / "matrix_second.json").write_text(json.dumps({str(other): dict(case=other, completed=total)}))
    with pytest.raises(ValueError, match="wave"):
        api["quality"](ref, run)


@pytest.mark.parametrize("change", ["missing", "extra", "swapped", "score"])
def test_quality_checks_generation_evidence(tmp_path, change):
    ref, run = quality_run(tmp_path, 80, 164)
    path = tmp_path / "rank7.wave2.partial.json"
    if change == "missing":
        path.unlink()  # Even a rank with no final tasks must report completion.
    elif change == "extra":
        (tmp_path / "rank0.wave3.partial.json").write_text(path.read_text())
    elif change == "swapped":
        (tmp_path / "rank0.wave0.partial.json").write_text((tmp_path / "rank1.wave0.partial.json").read_text())
    else:
        path = run / "samples.jsonl"
        path.write_text(path.read_text().replace('"completion": "HumanEval/0"', '"completion": "other"'))
    with pytest.raises(ValueError, match="HumanEval"):
        api["quality"](ref, run, 80)


@pytest.mark.parametrize("bs", [None, 128])
@pytest.mark.parametrize("answer,completion", [
    ("return 123", ""), ("return 123", "return 1"), ("return 123", None),
    (None, ""), ("   ", "   "), ("```python\n```", ""),
    ("prefix\n```python\nreturn 1\n```", "return 1"),
    ("```python\nfirst\n```\n```python\nsecond\n```", "second\n"),
])
def test_quality_rejects_wrong_or_empty_passing_code(tmp_path, bs, answer, completion):
    ref, run = quality_run(tmp_path, bs, 164 if bs else 32)
    rendered = api["read"](tmp_path / "rendered.json")
    rendered["rows"][0]["message"]["content"] = answer
    (tmp_path / "rendered.json").write_text(json.dumps(rendered))
    scores = run / "samples.jsonl"
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    rows[0]["completion"] = completion
    scores.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="HumanEval completion"):
        api["quality"](ref, run, bs)


@pytest.mark.parametrize("change", [{"extractor_sha": "0" * 64}, {"evalscope": "unknown"}])
def test_quality_rejects_unsupported_extractor_even_if_paired(tmp_path, change):
    ref, run = quality_run(tmp_path, None, 32)
    for path in (ref, run / "summary.json"):
        path.write_text(json.dumps(dict(api["read"](path), **change)))
    with pytest.raises(ValueError, match="extractor"):
        api["quality"](ref, run)


def test_quality_matches_first_code_block_and_keeps_empty_failures(tmp_path):
    ref, run = quality_run(tmp_path, 80, 163)
    rendered = api["read"](tmp_path / "rendered.json")
    rendered["rows"][0]["message"]["content"] = "Answer:\n```python\n    return 1\n```\n```\nother\n```"
    rendered["rows"][-1]["message"]["content"] = None
    (tmp_path / "rendered.json").write_text(json.dumps(rendered))
    scores = run / "samples.jsonl"
    rows = [json.loads(line) for line in scores.read_text().splitlines()]
    rows[0]["completion"] = "    return 1\n"
    rows[-1]["completion"] = ""
    scores.write_text("\n".join(json.dumps(row) for row in rows))
    assert api["quality"](ref, run, 80)["passed"] == 163
    rows[-1]["completion"] = "other"
    scores.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="HumanEval completion"):
        api["quality"](ref, run, 80)


def test_projection_requires_a_strict_speedup():
    select = runpy.run_path(str(BENCH / "qualify_projections.py"))["select_solution"]
    assert select({"deployed": 10}) is None
    assert select({1: 11, "deployed": 10}) is None
    assert select({1: 10, "deployed": 10}) is None
    assert select({1: 9, "deployed": 10, 0: 8}) == 0
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timings"):
            select({"deployed": bad, 1: 9})


@pytest.mark.parametrize("repeat", [1, 2])
@pytest.mark.parametrize("update", [
    {"strict_target_and_draft_ipc": False}, {"strict_target_and_draft_ipc": 1},
    {"input_len": 0}, {"output_len": 7}, {"repeat": 3}, {"concurrency": 16},
    {"requests_per_rank": 2}, {"accepted_per_step": [4, 3]}, {"accepted_per_step": [5, 3]},
])
def test_decode_checks_each_pass(tmp_path, decode_run, repeat, update):
    ref, summary = decode_run
    path = summary.parents[1] / f"repeat{repeat}" / "rank5.json"
    path.write_text(json.dumps(dict(api["read"](path), **update)))
    with pytest.raises(ValueError, match="workload|schedule"):
        api["decode"](ref, tmp_path, 0.05)


@pytest.mark.parametrize("update", [{"repeat": 2}, {"completed": 7}, {"eplb_mode": "frozen"},
                                    {"output_len": 9}, {"concurrency": 16}])
def test_decode_requires_learning_summary(tmp_path, decode_run, update):
    ref, summary = decode_run
    path = summary.parents[1] / "repeat1/summary.json"
    path.write_text(json.dumps(dict(api["read"](path), **update)))
    with pytest.raises(ValueError, match="dynamic"):
        api["decode"](ref, tmp_path, 0.05)


@pytest.mark.parametrize("update", [
    None, {}, {"step": 0}, {"step": -1}, {"step": True}, {"step": 2.0}, {"step": 1},
    {"step": 3}, {"generation": 2}, {"map_sha256": ""}, {"map_sha256": "b" * 64},
    {"window_rows": 0}, {"experts_moved_across_ranks": 7}, {"rebalance_ms": float("nan")},
    {"migration_ms": -1}, {"rebalance_ms": 5},
])
def test_decode_rejects_invalid_rebalance(tmp_path, decode_run, update):
    ref, summary = decode_run
    path = summary.parents[1] / "repeat1/rank5.json"
    rank = api["read"](path)
    events = rank["decode_eplb"]["rebalances"]
    events[-1] = dict(events[-1], **update) if update else update
    path.write_text(json.dumps(rank))
    with pytest.raises(ValueError, match="placement|rebalance"):
        api["decode"](ref, tmp_path, 0.05)


def test_decode_rejects_intermediate_map_disagreement(tmp_path, decode_run):
    ref, summary = decode_run
    first = summary.parents[1] / "repeat1"
    for rank in range(8):
        path = first / f"rank{rank}.json"
        record = api["read"](path)
        layout = record["decode_eplb"]
        layout["rebalances"][0]["map_sha256"] = ("b" if rank else "d") * 64
        layout["rebalances"][1]["generation"] = layout["end_generation"] = 2
        path.write_text(json.dumps(record))
    initial = first / "summary.json"
    initial.write_text(json.dumps(dict(api["read"](initial), eplb_changed_layouts=2)))
    with pytest.raises(ValueError, match="across ranks"):
        api["decode"](ref, tmp_path, 0.05)


def test_decode_rejects_discontinuous_generation(tmp_path, decode_run):
    ref, summary = decode_run
    for rank in range(8):
        path = summary.parent / f"rank{rank}.json"
        record = api["read"](path)
        record["decode_eplb"].update(start_generation=0, end_generation=0)
        path.write_text(json.dumps(record))
    summary.write_text(json.dumps(dict(api["read"](summary), eplb_start_generation=0)))
    with pytest.raises(ValueError, match="between passes"):
        api["decode"](ref, tmp_path, 0.05)
