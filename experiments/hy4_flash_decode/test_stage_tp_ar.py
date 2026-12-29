# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from stage_tp_ar import SHAPES, select


class CollectiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "events.log"
        self.data = [
            {
                "world": 2,
                "operations_per_graph": 16,
                "exact": True,
                "max_abs": 0,
                "m": m,
                "h": h,
                "median_us": {"aiter": 10, "rccl": 16},
                "samples_us": {"rccl": [16] * 9, "aiter": [10] * 9},
            }
            for m, h in sorted(SHAPES)
        ]

    def read(self):
        self.log.write_text("diagnostic\n" + "\n".join(map(json.dumps, self.data)))
        return set(select(self.log))

    def test_drop_slower(self):
        self.assertEqual(self.read(), SHAPES)
        self.data[0]["median_us"]["rccl"] = 8
        self.data[0]["samples_us"]["rccl"] = [8] * 9
        self.assertEqual(self.read(), SHAPES - {(4, 1536)})

    def test_duplicate_or_incomplete(self):
        self.data[-1] = self.data[0]
        with self.assertRaises(ValueError):
            self.read()
        self.data.pop()
        with self.assertRaises(ValueError):
            self.read()

    def test_reject_unverified(self):
        orig = self.data[0].copy()
        for k, v in [
            ("m", 0),
            ("world", 4),
            ("operations_per_graph", 1),
            ("max_abs", 0.1),
            ("exact", False),
            ("median_us", {"rccl": 100, "aiter": 10}),
            ("samples_us", {"rccl": [16] * 9, "aiter": [10] * 8}),
        ]:
            with self.subTest(k=k):
                self.data[0] = {**orig, k: v}
                with self.assertRaises(ValueError):
                    self.read()
