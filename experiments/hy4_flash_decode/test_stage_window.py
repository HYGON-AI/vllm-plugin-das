# SPDX-License-Identifier: Apache-2.0
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_window as sw
from graph_phases import PROJECTION, phases


class WindowTests(unittest.TestCase):
    def test_isolated_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            p = src / sw.SWAPATH
            p.parent.mkdir(parents=True)
            original = "class Test:\n    def method(self):\n" + sw.ROW + "\n"
            p.write_text(original)
            with self.assertRaises(ValueError):
                sw.stage(src, dst)
            self.assertFalse(dst.exists())
            with patch.object(sw, "PIN", hashlib.sha256(p.read_bytes()).hexdigest()):
                sw.stage(src, dst)
                self.assertEqual(original, p.read_text())
                self.assertEqual(
                    (dst / sw.SWAPATH).read_text(),
                    original.replace(sw.ROW, sw.FAST + sw.ROW),
                )
                with self.assertRaises(ValueError):
                    sw.stage(src, dst)

    def test_graph_spans(self):
        rows = []
        for i in range(4):
            args = {"correlation": i}
            rows.append(
                {
                    "cat": "cuda_runtime",
                    "name": "hipGraphLaunch",
                    "ph": "X",
                    "ts": i,
                    "args": args,
                }
            )
            for k in range(41 if i % 2 == 0 else 1):
                rows.append(
                    {
                        "cat": "kernel",
                        "ph": "X",
                        "args": args,
                        "ts": i * 1000 + k,
                        "dur": 10,
                        "name": PROJECTION if i % 2 == 0 else "draft",
                    }
                )
        spans = phases(rows)
        self.assertEqual(spans["target_ms"], 0.05)
        self.assertEqual(spans["cycle_ms"], 2.0)
        self.assertEqual(spans["draft_ms"], 0.01)
        with self.assertRaises(ValueError):
            phases(rows[:-1])
        with self.assertRaises(ValueError):
            phases(rows[1:])
