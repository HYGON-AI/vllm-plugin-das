# SPDX-License-Identifier: Apache-2.0
import unittest

from group_marks import groups


class TestGrouping(unittest.TestCase):
    def test_ranks_are_not_added(self):
        rows = [
            {
                "rank": r,
                "layer": l,
                "start": "experts",
                "end": "experts_done",
                "median_us": l + r,
                "min_us": 0,
                "max_us": 100,
            }
            for l in (4, 5, 6, 25)
            for r in range(4)
        ]
        dsa, swa = groups(rows)
        self.assertEqual((dsa["kind"], dsa["median_us"]), ("DSA", 16.5))
        self.assertEqual(swa["median_us"], 6.5)
        for bad in [
            [],
            rows[1:],
            rows + rows,
            rows[:-1] + [dict(rows[-1], median_us=float("nan"))],
        ]:
            with self.assertRaises(ValueError):
                groups(bad)
