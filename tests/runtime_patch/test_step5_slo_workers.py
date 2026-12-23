# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for the fixed-length Step5 SLO benchmark."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def bench(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / "benchmarks/step5_pd128"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "step5_fixed_slo", folder / "run_step5_128k_fixed_slo_20261109.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    return bench


@pytest.mark.parametrize("quick,sweep,limit,failures,first,first_power,maximum", [
    (True, False, 100, {100}, 100, None, None),
    (True, False, 128, {128}, 128, 128, None),
    (True, False, 1, {1}, 1, 1, None),
    (True, False, 100, set(), None, None, 100),
    (True, True, 128, {32, 128}, 32, 32, 64),
    (False, False, 100, {100}, 100, None, 90),
    (False, False, 128, {128, 118}, 128, 128, 108),
])
def test_failure_boundaries_in_report_and_stdout(
    bench, tmp_path, monkeypatch, capsys, quick, sweep, limit,
    failures, first, first_power, maximum,
):
    manifest = tmp_path / "deployment.json"
    manifest.write_text("{}", encoding="utf-8")
    args = SimpleNamespace(output_dir=tmp_path / "out", deployment_manifest=manifest,
                           quick_pd=quick, quick_pd_sweep=sweep, max_concurrency=limit,
                           metrics=[], seed=44, scrape_interval=1, timeout=30, endpoint="http://local")
    http = MagicMock()
    client = http.AsyncClient.return_value.__aenter__.return_value
    client.get.return_value = MagicMock()
    monkeypatch.setitem(sys.modules, "httpx", http)

    async def run_round(client, args, metrics, concurrency):
        return {"concurrency": concurrency, "slo_met": concurrency not in failures}

    monkeypatch.setattr(bench, "run_round", run_round)
    asyncio.run(bench.main(args))
    report = json.loads((args.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out.split("FIXED_128K_SUITE_COMPLETE ")[1])
    assert report["upper_boundary_failed_concurrency"] == first
    assert report["first_power_of_two_failure"] == first_power
    assert report["maximum_tested_slo_concurrency"] == maximum
    if quick and not sweep:
        assert [r["concurrency"] for r in report["rounds"]] == [limit]


@pytest.mark.parametrize("choices,usage,valid", [
    ([{"index": 0, "token_ids": [0, 1, 2, 3]}], None, True),
    ([{"token_ids": [0, 1, 2, 3], "finish_reason": "length"}], None, True),
    ([{"token_ids": [0, 1, 2, 3], "finish_reason": "error"}], None, False),
    ([{"token_ids": [0, 1, 2, 3], "finish_reason": "abort"}], None, False),
    ([{"index": 0, "token_ids": [0, 1, 2, 3]}], ["bad"], False),
    ([{"index": 0, "token_ids": "1234"}], None, False),
    ([{"index": 0, "token_ids": [1, None, 3, 4]}], None, False),
    ([{"index": 0, "token_ids": [-1, 2, 3, 4]}], None, False),
    ([{"index": 0, "token_ids": [True, 2, 3, 4]}], None, False),
    ([{"index": 1, "token_ids": [1, 2, 3, 4]}], None, False),
    ([{"index": 0, "token_ids": [1, 2]}, {"index": 1, "token_ids": [3, 4]}], None, False),
])
def test_slo_requires_one_valid_completion(bench, monkeypatch, choices, usage, valid):
    monkeypatch.setattr(bench, "make_prompt", lambda seed: [123])
    monkeypatch.setattr(bench, "OUTPUT_TOKENS", 4)
    ticks = iter([0., .01, .02, .03, .04])
    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    client = MagicMock()
    reply = MagicMock()
    client.stream.return_value.__aenter__.return_value = reply

    async def lines():
        yield "data: " + json.dumps({"choices": choices})
        yield "data: " + json.dumps({"choices": [{"index": 0, "token_ids": None}]})
        counts = {"prompt_tokens": bench.INPUT_TOKENS, "completion_tokens": 4}
        yield "data: " + json.dumps({"choices": [], "usage": counts if usage is None else usage})
        yield "data: [DONE]"

    reply.aiter_lines = lines
    args = SimpleNamespace(endpoint="http://local", model="step5")
    record = asyncio.run(bench.request(client, args, 1, 44))
    assert record["success"] is valid
    assert bench.summarize([record], 1)["slo_met"] is valid


@pytest.mark.parametrize("prefix,extra,valid", [
    ("data:", None, True),
    ("data:", "error", False),
    ("data: ", 'data:{"error":"late failure"}', False),
    ("data: ", 'data:{"choices":[{"index":0,"token_ids":[3]}]}', False),
])
def test_slo_reads_sse_data_with_or_without_a_space(bench, monkeypatch, prefix, extra, valid):
    monkeypatch.setattr(bench, "make_prompt", lambda seed: [123])
    monkeypatch.setattr(bench, "OUTPUT_TOKENS", 2)
    client = MagicMock()
    reply = MagicMock()
    client.stream.return_value.__aenter__.return_value = reply

    async def lines():
        yield prefix + json.dumps({"choices": [{"index": 0, "token_ids": [1, 2]}]})
        if extra == "error":
            yield prefix + json.dumps({"choices": [{"finish_reason": "error"}]})
        yield prefix + json.dumps({"usage": {"prompt_tokens": bench.INPUT_TOKENS, "completion_tokens": 2}})
        yield prefix + "[DONE]"
        if extra and extra != "error":
            yield extra

    reply.aiter_lines = lines
    args = SimpleNamespace(endpoint="http://local", model="step5")
    record = asyncio.run(bench.request(client, args, 1, 44))
    assert record["success"] is valid


def test_monitor_records_failed_sample_and_resumes(bench, tmp_path, monkeypatch, caplog):
    args = SimpleNamespace(output_dir=tmp_path, quick_pd=True, quick_pd_sweep=False,
                           seed=44, scrape_interval=.001)

    async def run():
        resumed = asyncio.Event()
        attempts = 0

        async def scrape(client, metrics, origin, phase):
            nonlocal attempts
            if phase == "during":
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("sample unavailable")
                resumed.set()
            return {"phase": phase, "stages": {"d": ["vllm:kv_cache_usage_perc 0.75"]}}

        async def request(client, args, index, seed):
            await asyncio.wait_for(resumed.wait(), 1)
            return dict(t_submit=0., t_first_token=.1, t_last_token=.11, t_finish=.12,
                        input_tokens=131072, output_tokens=4096, success=True)

        monkeypatch.setattr(bench, "request", request)
        monkeypatch.setattr(bench, "scrape", scrape)
        return await bench.run_round(None, args, {"d": "http://local"}, 1)

    summary = asyncio.run(run())
    assert "sample unavailable" in caplog.text
    assert summary["kv_cache"]["d"]["scrape_errors"] == 1
    trace = tmp_path / "c0001/kv-cache-metrics.jsonl"
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert rows[1]["phase"] == "during"
    assert "sample unavailable" in rows[1]["stages"]["d"]["error"]
    assert rows[2]["phase"] == "during" and isinstance(rows[2]["stages"]["d"], list)
    assert rows[-1]["phase"] == "after"


@pytest.mark.parametrize("worker_fails", [False, True])
def test_monitor_write_error_is_visible_after_drain(bench, tmp_path, monkeypatch, caplog, worker_fails):
    args = SimpleNamespace(output_dir=tmp_path, quick_pd=True, quick_pd_sweep=False,
                           seed=44, scrape_interval=60)
    phases = []
    open_file = Path.open

    def open_trace(path, *args, **kwargs):
        stream = open_file(path, *args, **kwargs)
        if path.name == "kv-cache-metrics.jsonl" and stream.writable():
            write = stream.write

            def write_sample(line):
                if json.loads(line)["phase"] == "during":
                    raise OSError("trace write failed")
                return write(line)

            stream.write = write_sample
        return stream

    async def scrape(client, metrics, origin, phase):
        phases.append(phase)
        return {"phase": phase, "stages": {}}

    async def request(client, args, index, seed):
        await asyncio.sleep(0)
        # A long-running worker must not delay reporting a broken monitor.
        assert "trace write failed" in caplog.text
        if worker_fails:
            raise RuntimeError("request failed")
        return dict(t_submit=0., t_first_token=.1, t_last_token=.11, t_finish=.12,
                    input_tokens=131072, output_tokens=4096, success=True)

    monkeypatch.setattr(Path, "open", open_trace)
    monkeypatch.setattr(bench, "request", request)
    monkeypatch.setattr(bench, "scrape", scrape)
    error = RuntimeError if worker_fails else OSError
    with pytest.raises(error, match="request failed" if worker_fails else "trace write failed"):
        asyncio.run(bench.run_round(None, args, {}, 1))
    assert phases == ["before", "during", "after"]
    assert "trace write failed" in caplog.text
    assert not (tmp_path / "c0001/summary.json").exists()


def test_request_failure_drains_workers_before_final_snapshot(bench, tmp_path, monkeypatch):
    events = []
    args = SimpleNamespace(output_dir=tmp_path, quick_pd=True, quick_pd_sweep=False,
                           seed=44, scrape_interval=60)

    async def run():
        started = asyncio.Event()

        async def request(client, args, index, seed):
            if index == 0:
                await started.wait()
                raise RuntimeError("request failed")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                events.append("drained")

        async def scrape(client, metrics, origin, phase):
            events.append(phase)
            return {}

        monkeypatch.setattr(bench, "request", request)
        monkeypatch.setattr(bench, "scrape", scrape)
        with pytest.raises(RuntimeError, match="request failed"):
            await bench.run_round(None, args, {}, 2)
        assert events[-2:] == ["drained", "after"]
        assert not (tmp_path / "c0002/summary.json").exists()

    asyncio.run(run())
