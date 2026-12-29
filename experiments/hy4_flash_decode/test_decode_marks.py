# SPDX-License-Identifier: Apache-2.0
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from decode_marks import LAYERS, intervals
from run_marks import summarize


class Event:
    def __init__(self, start):
        self.start = start

    def elapsed_time(self, end):
        return end.start - self.start


class TestMarks(unittest.TestCase):
    def test_measure_only_adjacent_layers_and_same_stream(self):
        m = [
            (4, "a", 1, Event(0)),
            (4, "b", 1, Event(0.5)),
            (4, "c", 2, Event(0.75)),
            (5, "d", 2, Event(1)),
            (11, "e", 2, Event(2)),
        ]
        self.assertEqual(
            intervals(m), [[4, "a", "b", 500], [4, "b", "c", None], [4, "c", "d", 250]]
        )
        with self.assertRaises(ValueError):
            intervals([m[1], m[0]])

    @patch("run_marks.SAMPLES", 2)
    def test_four_ranks(self):
        names = []
        for layer in LAYERS:
            steps = ["index"]
            if layer in (5, 13, 25, 41):
                steps += ["pool", "tail", "query", "mqa", "topk", "expand"]
            steps += [
                "mla",
                "attn_out",
                "chain",
                "chain_done",
                "route",
                "route_done",
                "prepare",
                "experts",
                "experts_done",
                "post",
                "post_done",
            ]
            names.extend((layer, n, 1) for n in steps)
        values = [
            [a, n, m, 10]
            for (a, n, _), (b, m, _) in itertools.pairwise(names)
            if a == b or a + 1 == b
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            for r in range(4):
                for i in range(2):
                    file = path / f"rank{r}_{i:02d}.json"
                    file.write_text(
                        json.dumps(
                            {
                                "markers": names,
                                "intervals_us": values,
                                "rank": r,
                                "sample": i,
                                "num_reqs": 8,
                                "rows": 32,
                            }
                        )
                    )
            out = summarize(path)
            self.assertEqual(len(out), len(values) * 4)
            self.assertTrue(all(x["median_us"] == 10 for x in out))
            obj = json.loads(file.read_text())
            obj["markers"].pop()
            file.write_text(json.dumps(obj))
            with self.assertRaises(RuntimeError):
                summarize(path)
