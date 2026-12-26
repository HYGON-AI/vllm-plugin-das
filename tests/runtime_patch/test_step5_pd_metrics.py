# SPDX-License-Identifier: Apache-2.0
"""Match benchmark timestamps to the P/D transfer attempt that produced them."""
import json
from pathlib import Path
import runpy

import pytest


METRICS = runpy.run_path(str(Path(__file__).parents[2] / "benchmarks/step5_pd128/pd_request_metrics.py"))


def _row(name, **overrides):
    row = dict(request_id=name, transfer_id="same", request_start_timestamp=10.,
               first_token_timestamp=11., last_token_timestamp=12.,
               request_finish_timestamp=13., input_tokens=131072, completion_tokens=4096,
               strict_stream_valid=True)
    return {**row, **overrides}


def _event(kind, timestamp, **overrides):
    return dict(event=kind, transfer_id="same", perf_counter=timestamp, **overrides)


@pytest.mark.parametrize("reverse", [False, True])
def test_pd_attempts_keep_distinct_admission_and_finish_times(reverse):
    rows = [_row(name, transfer_attempt_id=name, request_finish_timestamp=None)
            for name in ("A", "B")]
    events = [
        _event("request", 10.2, transfer_attempt_id="A", proxy_admitted=10.11),
        _event("request", 10.98, transfer_attempt_id="B"),
        _event("done", 12.5, transfer_attempt_id="A"),
        _event("done", 22., transfer_attempt_id="B"),
    ]
    if reverse:
        events.reverse()
    records, summary = METRICS["summarize_pd"](rows, events, 2, proxy_finish_fallback=True)
    assert [record["t_admit"] for record in records] == pytest.approx([.11, .98])
    assert [record["t_finish"] for record in records] == [2.5, 12.]
    assert summary["batch_seconds"] == 12.
    assert summary["output_tps"] == pytest.approx(8192 / 12.)


@pytest.mark.parametrize("kind", ["request", "done"])
@pytest.mark.parametrize("attributes", [{}, {"transfer_attempt_id": "A"}])
def test_duplicate_proxy_events_are_ambiguous(kind, attributes):
    events = [_event("request", 10.1, **attributes), _event("done", 12.1, **attributes)]
    with pytest.raises(ValueError, match="duplicate"):
        METRICS["summarize_pd"]([_row("A", **attributes)], events + [_event(kind, 10.2, **attributes)], 1)


@pytest.mark.parametrize("value", ["false", "true", 1, None])
def test_invalid_validation_flag_cannot_count_as_a_success(value):
    with pytest.raises(ValueError, match="strict_stream_valid"):
        METRICS["summarize_pd"](
            [_row("A", strict_stream_valid=value)], [_event("request", 10.1)], 1,
        )


def test_duplicate_client_row_cannot_double_throughput():
    with pytest.raises(ValueError, match="duplicate"):
        METRICS["summarize_pd"]([_row("A"), _row("B")], [_event("request", 10.1)], 2)


@pytest.mark.parametrize("missing", ["admission", "finish"])
def test_unrelated_attempt_cannot_supply_missing_timestamps(missing):
    row = _row("A", transfer_attempt_id="A", request_finish_timestamp=None)
    events = [_event("request", 10.1, transfer_attempt_id="B" if missing == "admission" else "A"),
              _event("done", 12.1, transfer_attempt_id="B" if missing == "finish" else "A")]
    with pytest.raises(ValueError, match="missing"):
        METRICS["summarize_pd"]([row], events, 1, proxy_finish_fallback=True)


@pytest.mark.parametrize("end", [None, float("inf"), 21., 25.])
def test_late_failed_request_never_shortens_batch(end):
    rows = [_row("A"), _row("B", transfer_id=None, strict_stream_valid=False,
                            request_start_timestamp=22., request_finish_timestamp=end,
                            first_token_timestamp=None, last_token_timestamp=None,
                            completion_tokens=0)]
    _, result = METRICS["summarize_pd"](rows, [_event("request", 10.1)], 1)
    assert result["success_count"] == 1
    if end == 25.:
        assert result["missing_finish_count"] == 0
        assert result["batch_seconds"] == 15.
        assert result["output_tps"] == pytest.approx(4096 / 15.)
    else:
        assert result["missing_finish_count"] == 1
        assert result["batch_seconds"] is result["output_tps"] is result["total_tps"] is None


def test_legacy_metrics_and_failures_without_transfer_ids(tmp_path):
    rows = [_row("A"), _row("B", transfer_id=None, strict_stream_valid=False),
            _row("C", transfer_id=None, strict_stream_valid=False)]
    events = [_event("request", 10.1), _event("prefill_done", 10.5)]
    summary = METRICS["write_pd_metrics"](tmp_path, rows, events, 3)
    assert summary["request_count"] == 3 and summary["success_count"] == 1
    assert summary["output_tps"] == pytest.approx(4096 / 3.)
    records = [json.loads(line) for line in (tmp_path / "pd-requests.jsonl").read_text().splitlines()]
    assert records[0]["t_admit"] == pytest.approx(.1)
    assert records[1]["t_admit"] is records[2]["t_admit"] is None
