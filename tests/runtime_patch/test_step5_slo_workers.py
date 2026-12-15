# SPDX-License-Identifier: Apache-2.0
"""Offline request failure must drain workers before closing round logs."""
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_request_failure_drains_workers_before_final_snapshot(tmp_path, monkeypatch):
    folder = Path(__file__).resolve().parents[2] / "benchmarks/step5_pd128"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "step5_fixed_slo", folder / "run_step5_128k_fixed_slo_20261109.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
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
