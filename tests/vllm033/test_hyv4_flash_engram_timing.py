# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the standalone Flash Engram timing collector."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = (Path(__file__).resolve().parents[2] /
          "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/engram_timing.py")
spec = importlib.util.spec_from_file_location("engram_timing", SOURCE)
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


class TestEngramTiming(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "timings"
        env = patch.dict(os.environ, {timing.ENV: str(self.root), "RANK": "99"})
        env.start()
        self.addCleanup(env.stop)

    def emit(self, rank, layer=2, **changes):
        group = SimpleNamespace(rank_in_group=rank)
        dist = SimpleNamespace(get_ep_group=lambda: group)
        start = (1000 * layer + rank) * 1_000_000
        record = dict(run_id="test", layer_id=layer, inode=100 + layer,
                      mapped_bytes=1 << 35, mode="serial", started_ns=start,
                      received_ns=start + 1_000_000, checked_ns=start + 3_000_000,
                      locked_ns=start + 6_000_000, registered_ns=start + 10_000_000,
                      validated_ns=start + 15_000_000, ended_ns=start + 21_000_000)
        record.update(changes)
        with patch.dict(sys.modules, {"vllm.distributed": dist}), patch.object(
                os, "getpid", return_value=2000 + rank):
            timing.record_attach(**record)

    def test_disabled_and_invalid_paths_do_not_break_attach(self):
        del os.environ[timing.ENV]
        self.emit(1)
        self.assertFalse(self.root.exists())
        os.environ[timing.ENV] = "relative"
        with self.assertLogs(timing.logger, level="WARNING") as logs:
            self.emit(1)
        self.assertIn("absolute", logs.output[0])
        self.root.touch()
        os.environ[timing.ENV] = str(self.root)
        with self.assertLogs(timing.logger, level="WARNING"):
            self.emit(1)

    def test_all_layers_pid_files_and_phase_boundaries(self):
        with self.assertLogs(timing.logger, level="INFO") as logs:
            for rank in range(16):
                for layer in (2, 12, 22, 32):
                    self.emit(rank, layer)
        self.assertEqual(len(logs.output), 64)
        self.assertEqual(len(list(self.root.glob("*.jsonl"))), 16)
        records = (self.root / "engram-2003.jsonl").read_text().splitlines()
        self.assertEqual(len(records), 4)
        row = json.loads(records[0])
        self.assertEqual(row["rank"], 3)
        self.assertEqual(row["elapsed_ms"], dict(receive=1, check=2, lock_wait=3, register=4,
                                                 validate=5, release=6, total=21))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(timing.main([str(self.root)]), 0)
        data = json.loads(out.getvalue())
        self.assertTrue(data["complete"])
        self.assertEqual(data["count"], 64)
        for layer in data["layers"].values():
            self.assertEqual(layer["ranks"], list(range(16)))
            self.assertEqual(layer["wall_ms"], 36)
            self.assertEqual(layer["phases_ms"]["register"]["sum"], 64)
            self.assertEqual(layer["register_union_ms"], 19)
            self.assertEqual(layer["register_peak_concurrency"], 4)
            self.assertEqual(layer["workers"][3]["pid"], 2003)
            self.assertEqual(layer["phases_ms"]["total"]["median"], 21)

    def test_run_isolation_missing_duplicate_and_unexpected_ranks(self):
        self.emit(0)
        self.emit(0)
        self.emit(16)
        self.emit(1, run_id="other")
        with self.assertRaisesRegex(ValueError, "Multiple runs"):
            timing.summarize(self.root)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(timing.main([str(self.root), "--run-id", "test"]), 1)
        data = timing.summarize(self.root, run_id="test")
        self.assertFalse(data["complete"])
        self.assertEqual(data["layers"]["2"]["missing"], list(range(1, 16)))
        self.assertEqual(data["layers"]["2"]["duplicates"], [0])
        self.assertEqual(data["layers"]["2"]["unexpected"], [16])
        self.assertEqual(data["layers"]["12"]["count"], 0)

    def test_mismatched_table_and_invalid_intervals(self):
        self.emit(0)
        self.emit(1, inode=999)
        opts = dict(layers=(2,), expected_ranks=2)
        self.assertFalse(timing.summarize(self.root, **opts)["complete"])
        path = self.root / "engram-2001.jsonl"
        row = json.loads(path.read_text())
        row["locked_ns"] = row["registered_ns"] + 1
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            timing.summarize(self.root, **opts)
        path.write_text('{"interrupted":')
        with self.assertRaisesRegex(ValueError, "engram-2001.jsonl:1:"):
            timing.summarize(self.root, **opts)


if __name__ == "__main__":
    unittest.main()
