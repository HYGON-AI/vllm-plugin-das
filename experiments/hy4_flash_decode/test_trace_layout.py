# SPDX-License-Identifier: Apache-2.0
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_d_trace import run


class TestLayout(unittest.TestCase):
    def test_ranks_and_overlap(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)

            def write(dp, tp, tag):
                f = folder / f"{tag}_dp{dp}_pp0_tp{tp}_dcp0_ep0_rank0.pt.trace.json.gz"
                with gzip.open(f, "wt") as out:
                    json.dump(
                        {
                            "traceEvents": [
                                {
                                    "ts": t,
                                    "dur": 100,
                                    "cat": "kernel",
                                    "name": "k",
                                    "args": {"stream": i},
                                }
                                for i, t in ((0, 0), (1, 20), (0, 100))
                            ]
                        },
                        out,
                    )
                return f

            for dp in range(2):
                for tp in range(2):
                    write(dp, tp, "test")
            ranks = run(folder, 2, 2, 1)
            self.assertEqual((ranks[2]["dp"], ranks[2]["tp"]), (1, 0))
            self.assertEqual(ranks[2]["busy_union_ms"], 0.2)
            self.assertEqual(ranks[2]["top_by_total"][0]["total_ms"], 0.3)
            self.assertEqual(ranks[2]["busy_by_stream_ms"], {"0": 0.2, "1": 0.1})
            for d, t in [(1, 2), (3, 2), (2, 1), (1, 4)]:
                with self.assertRaises(ValueError):
                    run(folder, d, t)
            write(0, 0, "another")
            with self.assertRaises(ValueError):
                run(folder, 2, 2)
