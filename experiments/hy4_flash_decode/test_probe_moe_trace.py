# SPDX-License-Identifier: Apache-2.0
import unittest

from probe_moe_trace import summarize


class TestCoverage(unittest.TestCase):
    def test_overlapping_streams(self):
        def e(key, start, dur):
            return {"cat": key, "ts": start, "dur": dur, "name": key}

        result = summarize(
            [
                e("cpu_op", 0, 100),
                e("kernel", 3, 8),
                e("kernel", 0, 6),
                e("gpu_memcpy", 1, 1),
                e("gpu_memset", 13, 2),
            ]
        )
        self.assertEqual(result["events"], 4)
        self.assertEqual(result["busy_us"], 13)
        self.assertEqual(result["counts"]["kernel"], 2)

    def test_missing(self):
        self.assertEqual(summarize([]), {"events": 0, "busy_us": 0, "counts": {}})
