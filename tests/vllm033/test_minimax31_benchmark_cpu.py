# SPDX-License-Identifier: Apache-2.0
"""Validate the benchmark's workload, metric direction and per-task verdicts."""

import json
from pathlib import Path
import runpy

import pytest


api = runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/minimax31/compare.py"))


def test_decode_uses_full_batch(tmp_path):
    ref = tmp_path / "baseline.json"
    base = dict(concurrency=8, input_len=64, output_len=8, full_batch_output_tps=100,
                mean_tpot_ms=10)
    ref.write_text(json.dumps([base]))
    first = tmp_path / "c8/repeat1"
    last = first.parent / "repeat2"
    first.mkdir(parents=True)
    last.mkdir()
    row = dict(base, repeat=2, completed=8, eplb_mode="frozen", eplb_changed_layouts=0,
               eplb_rebalance_ms_by_step=[], output_tps=50)
    for i in range(8):
        layout = dict(start_map_sha256="a", end_map_sha256="a", rebalances=[])
        rank = dict(rank=i, strict_target_and_draft_ipc=True, input_len=64,
                    accepted_per_step=[4, 4], decode_eplb=layout)
        (last / f"rank{i}.json").write_text(json.dumps(rank))
        layout["rebalances"] = [{"step": 1}]
        (first / f"rank{i}.json").write_text(json.dumps(rank))
    summary = last / "summary.json"
    summary.write_text(json.dumps(row))
    assert api["decode"](ref, tmp_path, 0.05)["passed"] == 1
    row["mean_tpot_ms"] = 10.51
    summary.write_text(json.dumps(row))
    assert api["decode"](ref, tmp_path, 0.05)["passed"] == 0
    row["eplb_changed_layouts"] = 1
    summary.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Placement"):
        api["decode"](ref, tmp_path, 0.05)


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
