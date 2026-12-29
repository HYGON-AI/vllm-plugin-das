# SPDX-License-Identifier: Apache-2.0
import unittest

from graph_intervals import intervals


def e(t, d, c, kind="kernel"):
    return {
        "ts": t,
        "dur": d,
        "cat": kind,
        "name": "hipGraphLaunch" if kind == "cuda_runtime" else "x",
        "args": {"correlation": c},
    }


class TestIntervals(unittest.TestCase):
    def test_nested_and_boundary(self):
        events = [
            e(-4, 19, 7, "cuda_runtime"),
            e(0, 10, 7),
            e(3, 1, 8),
            e(20, 10, 7),
            e(31, 20, 8),
        ]
        r = intervals(events, 2, 42, 1)
        self.assertAlmostEqual(r["ms_per_cycle"]["uncovered"], 0.011)
        self.assertAlmostEqual(r["ms_per_cycle"]["same_launch"], 0.010)
        self.assertAlmostEqual(r["ms_per_cycle"]["same_launch_cpu_overlap"], 0.005)
        self.assertEqual(r["within_launch_pairs"][0]["count"], 1)

    def test_unverified(self):
        events = [e(0, 1, 7), e(20, 1, 7)]
        self.assertEqual(intervals(events, 0, 21, 1)["launches_with_gaps"], 0)
        with self.assertRaises(ValueError):
            intervals(events + [e(-4, 1, 7, "cuda_runtime")] * 2, 0, 21, 1)
