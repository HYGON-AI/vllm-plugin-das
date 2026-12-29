# SPDX-License-Identifier: Apache-2.0
import unittest

from communication_tp import align, classify


class TestCollectives(unittest.TestCase):
    def test_intervals(self):
        r = align([("a", i, 10 + i) for i in range(4)])
        self.assertEqual(r["common"], 7)
        self.assertEqual(r["duration_mean"], 10)
        self.assertEqual(r["start_to_last_mean"], 1.5)
        self.assertEqual(r["last_rank"], 3)
        self.assertEqual(classify("Cijk_Alik_Bljk_BBH_MT64x32x128_TT"), "before_bbh")
        self.assertEqual(classify("other_bbh"), "other")

    def test_rejects_mismatch(self):
        for row in [("b", 0, 10), ("a", 10, 12), ("a", 0, float("nan")), ("a", 1, 0)]:
            with self.assertRaises(ValueError):
                align([("a", 0, 10)] * 3 + [row])
        with self.assertRaises(ValueError):
            align([("a", 0, 10)] * 3)
