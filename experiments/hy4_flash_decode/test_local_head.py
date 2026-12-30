# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

import decode_summary as summary
import head_policy


class LMTable(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for backend in ("roc", "lt"):
            meta = {
                "event": "meta",
                "provider": backend,
                "rows": [8],
                "hardware": {"cu": 64, "arch": "gfx938"},
                "sha256": "ab" * 32,
                "weight_bytes": 120832 * 3072 * 2 // 4,
            }
            rows = [meta]
            for layout in ("NN", "TN"):
                row = {"provider": backend, "m": 8, "layout": layout}
                rows.extend(
                    [
                        dict(row, event="start", torch_us=350, ids=1),
                        dict(
                            row,
                            event="exact",
                            idx=123,
                            us=127,
                            torch_us=350,
                            native=[127] * 5,
                            control=[350] * 5,
                            pct=60,
                        ),
                        dict(row, event="best", exact=1),
                    ]
                )
            rows.append({"event": "done"})
            self.write(backend, rows)

    def write(self, name, rows):
        (self.root / (name + ".log")).write_text(
            "".join(json.dumps(i) + "\n" for i in rows)
        )

    def entries(self, name):
        return [
            json.loads(l)
            for l in (self.root / (name + ".log")).read_text().splitlines()
        ]

    def test_select(self):
        table = head_policy.collect(self.root, 4)
        self.assertEqual(table["mapping"][0]["idx"], 123)
        self.assertEqual(table["mapping"][0]["provider"], "roc")
        self.assertEqual(table["mapping"][0]["layout"], "NN")
        with self.assertRaises(ValueError):
            head_policy.collect(self.root, 2)

    def test_incomplete(self):
        rows = self.entries("roc")
        self.write("roc", rows[:-1])
        with self.assertRaises(ValueError):
            head_policy.collect(self.root, 4)
        self.write("roc", rows)
        self.write("roc2", rows)
        with self.assertRaises(ValueError):
            head_policy.collect(self.root, 4)

    def test_ambiguous(self):
        rows = self.entries("lt")
        rows[0]["sha256"] = "cd" * 32
        self.write("lt", rows)
        with self.assertRaises(ValueError):
            head_policy.collect(self.root, 4)

    def test_invalid_times(self):
        for diff in (
            {"us": 133},
            {"idx": -1},
            {"us": 349, "native": [349] * 5},
            {"control": [123] * 4},
            {"native": [0, 0, 127, 128, 128]},
        ):
            with self.subTest(diff=diff):
                rows = self.entries("roc")
                rows[2] = (
                    dict(rows[2], idx=123, us=127, native=[127] * 5, control=[350] * 5)
                    | diff
                )
                self.write("roc", rows)
                with self.assertRaises(ValueError):
                    head_policy.collect(self.root, 4)

    def test_topology(self):
        self.assertEqual(summary.topology(2, 4, True), "TP2×DP4+EP8")
        self.assertEqual(summary.topology(4, 1, False), "TP4")
        self.assertEqual(summary.topology(1, 8, True), "DP8+EP8")
        self.assertEqual(summary.topology(2, 2, False), "TP2+DP2")
        with self.assertRaises(ValueError):
            summary.topology(2, 0, True)
