# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.dspine2 import prefill_trace

trace = runpy.run_path(
    str(Path(__file__).parents[2] / "tools/dspine2_prefill_trace.py")
)


def test_disabled(monkeypatch):
    monkeypatch.delenv("DAS_DSPINE2_PREFILL_TRACE_DIR", raising=False)
    prefill_trace.configure(NS())


def test_pipeline_timing(tmp_path, monkeypatch):
    monkeypatch.setenv("DAS_DSPINE2_PREFILL_TRACE_DIR", str(tmp_path))
    times = iter([0, 1, 3, 5, 6, 7, 8, 9, 10, 11, 12])
    monkeypatch.setattr(prefill_trace, "monotonic_ns", lambda: next(times) * 1_000_000)
    r = NS(
        request_id="a",
        num_computed_tokens=32,
        num_prompt_tokens=128,
        prompt_token_ids=["secret"],
    )

    def advance(out):
        r.num_computed_tokens += out.total_num_scheduled_tokens

    s = NS(
        vllm_config=NS(parallel_config=NS(data_parallel_rank=1)),
        requests={"a": r},
        waiting=[],
        add_request=lambda req: req,
        _update_after_schedule=advance,
        update_from_output=lambda out, result: result,
    )
    prefill_trace.configure(s)
    assert s.add_request(r) is r

    def batch(n):
        return NS(
            total_num_scheduled_tokens=n, num_scheduled_tokens={"a": n} if n else {}
        )

    a, b, c, empty = map(batch, [32, 32, 32, 0])
    s._update_after_schedule(empty)
    s._update_after_schedule(a)
    s._update_after_schedule(b)
    assert s.update_from_output(a, 42) == 42
    s.update_from_output(b, None)
    s._update_after_schedule(c)
    s.update_from_output(c, None)
    (path,) = tmp_path.glob("prefill-1-*.jsonl")
    assert "secret" not in path.read_text()
    (req,) = trace["parse"](path, 1)
    row = trace["summarize"](req)
    assert (row["hit"], row["sizes"], row["outstanding_ms"]) == (
        32,
        "32 32 32",
        "4.000 4.000 1.000",
    )
    assert row["queue_ms"] == 1
    assert row["service_ms"] == 9
    assert row["gaps_ms"] == 2
    assert row["engine_ms"] == 10


def test_incomplete_trace(tmp_path):
    path = tmp_path / "prefill-0-1.jsonl"
    path.write_text(json.dumps(["enqueue", 1, "a", 128]) + "\n")
    (req,) = trace["parse"](path, 0)
    with pytest.raises(ValueError, match="incomplete"):
        trace["summarize"](req)
