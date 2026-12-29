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

    def test_remap_anchors(self):
        from remap_intervals import intervals

        events = []
        for n in range(42):
            if n in (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41):
                events.append({"name": "_expand_groups", "ts": n * 50})
            events.append({"name": "sparse_mla_index_remap_kernel", "ts": n * 50 + 1})
        rows = intervals(events, 321)
        self.assertEqual(len(rows), 41)
        self.assertEqual(sum(x["nxt"] == "ds" for x in rows), 11)
        self.assertTrue(all(x["span_us"] == 50 for x in rows))
        with self.assertRaises(ValueError):
            intervals(events[:-1], 321)
        with self.assertRaises(ValueError):
            intervals(events[:-2] + events[-1:], 321)

    def test_rope_patch(self):
        import stage_rope as sr

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "w"
            dst = Path(tmp) / "wr"
            p = src / sr.ROOT / "indexpool_ops.py"
            p.parent.mkdir(parents=True)
            text = sr.ANCHOR + "    return x\n"
            p.write_text(text)
            with patch.object(
                sr, "PINS", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()}
            ):
                sr.stage(src, dst)
                p.write_text(text + "\n")
                with self.assertRaises(ValueError):
                    sr.stage(src, Path(tmp) / "new")
            self.assertEqual(
                (dst / sr.ROOT / p.name).read_text(),
                sr.ANCHOR + sr.FAST + "    return x\n",
            )
            self.assertEqual(
                (dst / sr.ROOT / "_d_rope.py").read_text(),
                Path(__file__).with_name("d_rope.py").read_text(),
            )
