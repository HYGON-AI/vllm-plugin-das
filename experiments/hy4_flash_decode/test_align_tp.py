# SPDX-License-Identifier: Apache-2.0
import unittest

from align_tp import cycles, overlap


def event(n, t, d):
    return {"ts": t, "dur": d, "name": n, "cat": "kernel"}


class TpWindow(unittest.TestCase):
    def test_union(self):
        e = [
            event("ncclDevKernel", 0, 100),
            event("allreduce", 50, 150),
            event("gemm", 160, 180),
        ]
        self.assertEqual(
            overlap(e), {"collectives": 0.16, "overlap": 0.04, "matmul": 0.14}
        )

    def test_shift(self):
        trace = {
            r: [event("_flash_sigmoid_gate", t + r, 50) for t in range(0, 800, 100)]
            for r in range(4)
        }
        trace[2] = trace[2][2:]
        r = cycles(trace, 2)
        self.assertEqual(r["cycles"], 2)
        self.assertEqual(r["ranks"][1]["first_cycle"], 1)
        self.assertAlmostEqual(r["ranks"][2]["unattributed_ms_per_cycle"], 0.1)
        self.assertEqual(r["marker_start_skew_median_us"], 3)
        trace[0].pop()
        with self.assertRaises(ValueError):
            cycles(trace, 2)
