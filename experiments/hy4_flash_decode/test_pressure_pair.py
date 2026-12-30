# SPDX-License-Identifier: Apache-2.0
import unittest

from pressure_pair import combine, divide


class TestPair(unittest.TestCase):
    def data(self):
        rows = [
            {
                "start_times": [t] * 100,
                "ttfts": [0.1] * 100,
                "itls": [[0.1] * 9] * 100,
                "mean_tpot_ms": 100.0,
                "duration": 1.0,
                "completed": 100,
                "failed": 0,
                "total_output_tokens": 1000,
            }
            for t in (0.0, 0.05)
        ]
        checks = [
            {
                "active_engines": 1,
                "clean": True,
                "by_engine": {
                    0: {
                        "hits": 9999,
                        "queries": 10000,
                        "accepted": 6915,
                        "draft_tokens": 10000,
                    }
                },
            }
            for _ in range(2)
        ]
        return rows, checks

    def test_no_overlap_of_shards(self):
        rows = [(str(i) + "\n").encode("utf-8") for i in range(200)]
        a, b = divide(b"".join(rows))
        self.assertEqual((a, b), (b"".join(rows[::2]), b"".join(rows[1::2])))
        with self.assertRaises(RuntimeError):
            divide(a)

    def test_common_window(self):
        data = combine(*self.data(), 64, 10, 110000, "256k", (64, 0))
        self.assertTrue(data["valid_internal"])
        self.assertAlmostEqual(data["tpm"], 2000 * 60 / (1.05 * 8))
        self.assertAlmostEqual(data["overlap"], 0.95 / 1.05)
        self.assertAlmostEqual(data["tpot"], 100)
        self.assertAlmostEqual(data["p99"], 100)
        self.assertAlmostEqual(data["ttft"], 100)
        self.assertFalse(data["submission_grade"])

    def test_failure_and_skew(self):
        rows, checks = self.data()
        rows[0]["failed"] = 1
        with self.assertRaises(RuntimeError):
            combine(rows, checks, 64, 10, 110000, "256k", (64, 0))
        rows, checks = self.data()
        rows[0]["start_times"] = [1.5] * 100
        self.assertFalse(
            combine(rows, checks, 64, 10, 110000, "256k", (64, 0))["valid_internal"]
        )
        self.assertFalse(
            combine(*self.data(), 64, 10, 110000, "256k", (63, 4))["valid_internal"]
        )
        checks[0]["clean"] = False
        with self.assertRaises(RuntimeError):
            combine(rows, checks, 64, 10, 110000, "256k", (64, 0))
