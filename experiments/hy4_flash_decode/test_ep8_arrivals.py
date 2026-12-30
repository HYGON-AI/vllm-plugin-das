# SPDX-License-Identifier: Apache-2.0
import math
import random
from unittest import TestCase

from ep8_arrivals import Timeline, analyze


class Gaps(TestCase):
    def test_spans(self):
        r = random.Random(31)
        for _ in range(50):
            ranges = [
                sorted([r.randint(0, 90), r.randint(0, 100)])
                for _ in range(r.randint(0, 8))
            ]
            t = Timeline(ranges)
            s = {j for a, b in ranges for j in range(a, b)}
            for a in range(110):
                b = a + r.randint(0, 9)
                self.assertEqual(t.before(b) - t.before(a), len(s & set(range(a, b))))
                self.assertEqual(t.intersects(a, b), bool(s & set(range(a, b))))

    def test_other_request(self):
        # First wait ends at 1. The second starts at 1.25 and ends at 1.5.
        # Of [1,1.25), [1.25,2), [1.5,2), only the middle one overlaps.
        record = {
            "completed": 2,
            "failed": 0,
            "start_times": [0, 1.25],
            "ttfts": [1, 0.25],
            "output_lens": [5, 3],
            "itls": [[0.25, 0.75], [0.5]],
            "mean_tpot_ms": 250,
        }
        proof = analyze(record, 500)
        self.assertEqual(proof["pending_wall_pct"], 62.5)
        self.assertEqual(proof["long_pending"]["events"], 1)
        self.assertEqual(proof["long_free"]["events"], 1)
        self.assertEqual(proof["free"]["events"], 2)
        self.assertEqual(proof["long_gaps_per_token_ms"], 218.75)
        self.assertEqual(proof["overlap_per_token_ms"], 31.25)
        for k, v in [
            ("completed", 1),
            ("failed", 1),
            ("errors", ["error"]),
            ("itls", [[], []]),
            ("ttfts", [0.5, -1]),
            ("output_lens", [1, 3]),
            ("start_times", [0, math.nan]),
            ("mean_tpot_ms", 0),
        ]:
            with self.assertRaises(ValueError):
                analyze(dict(record, **{k: v}))

    def test_no_wait(self):
        proof = analyze(
            {
                "completed": 1,
                "start_times": [1],
                "ttfts": [0],
                "output_lens": [3],
                "itls": [[0.1]],
                "mean_tpot_ms": 50,
            }
        )
        self.assertIsNone(proof["pending"]["p99_ms"])
        self.assertEqual(proof["overlap_per_token_ms"], 0)
        self.assertEqual(proof["long_free"]["events"], 1)
