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


def test_strict_prefill_checks_all_metrics(tmp_path):
    ref = tmp_path / "reference"
    run = tmp_path / "run"
    row = dict(id="case", bs=1, completed=1, rate=1, rows_sha256="a", cache_min=131072,
               input_throughput=100, mean_ttft_ms=100, p95_ttft_ms=100)
    client = dict(native_serving_sha256="a", original_backend_source_sha256="b",
                  adapted_backend_source_sha256="c")
    req = dict(id=1, prompt_tokens=147456, cached_tokens=131072, completion_tokens=1,
               success=True)
    for root in (ref, run):
        (root / "case").mkdir(parents=True)
        (root / "client_provenance.json").write_text(json.dumps(client))
        (root / "case/requests.json").write_text(json.dumps([req]))
    budget = dict(prewarm_budget=65536, suffix_budget=49152,
                  steps=[dict(computed=c, tokens=65536, token_budget=65536) for c in (0, 65536)])
    (run / "case/scheduler_budget.json").write_text(json.dumps(budget))
    (ref / "summary.json").write_text(json.dumps([row]))
    for throughput, p95, code in [(95, 105, 0), (94, 105, 1), (95, 106, 1)]:
        actual = dict(row, input_throughput=throughput, p95_ttft_ms=p95)
        (run / "summary.json").write_text(json.dumps([actual]))
        report = compare_cli("prefill", ref, "--strict", run=run, code=code)
        assert report["qualified"] == (code == 0)


def test_equal_score_can_hide_regressions(tmp_path):
    ref = tmp_path / "reference.json"
    base = dict(total=3, completed=3, passed=1, failed_ids=["HumanEval/1", "HumanEval/2"],
                thinking_mode="disabled", reasoning_present=0, evalscope="test",
                evaluator_sha="a", extractor_sha="b", parser_sha=None)
    ref.write_text(json.dumps(base))
    actual = dict(base, failed_ids=["HumanEval/0", "HumanEval/2"])
    (tmp_path / "summary.json").write_text(json.dumps(actual))
    rows = []
    for i in range(3):
        task = f"HumanEval/{i}"
        rows.append(json.dumps(dict(task_id=task, result=dict(task_id=task, passed=i == 1))))
    samples = tmp_path / "samples.jsonl"
    samples.write_text("\n".join(rows))
    result = api["quality"](ref, tmp_path)
    assert result["regressions"] == ["HumanEval/0"]
    assert result["improved"] == ["HumanEval/1"]
    assert result["still_failing"] == ["HumanEval/2"]
    samples.write_text("\n".join(rows + rows[:1]))
    with pytest.raises(ValueError, match="unique"):
        api["quality"](ref, tmp_path)


@pytest.mark.parametrize("mode,total,required", [("enabled", 164, 156), ("disabled", 32, 32)])
def test_strict_quality(tmp_path, mode, total, required):
    ref = tmp_path / "reference.json"
    base = dict(total=total, completed=total, passed=total, failed_ids=[], thinking_mode=mode,
                reasoning_present=total if mode == "enabled" else 0, evalscope="test",
                evaluator_sha="a", extractor_sha="b", parser_sha=None)
    ref.write_text(json.dumps(base))
    tasks = [f"HumanEval/{i}" for i in range(total)]
    for passed, code in [(required - 1, 1), (required, 0)]:
        summary = dict(base, passed=passed, failed_ids=tasks[passed:])
        (tmp_path / "summary.json").write_text(json.dumps(summary))
        (tmp_path / "samples.jsonl").write_text("\n".join(
            json.dumps(dict(task_id=t, result=dict(task_id=t, passed=i < passed)))
            for i, t in enumerate(tasks)
        ))
        assert compare_cli("quality", ref)["passed"] == passed
        report = compare_cli("quality", ref, "--strict", "--tolerance", "0.5", code=code)
        assert report["required"] == required
        assert report["qualified"] == (code == 0)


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
