# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from stage_fwht import SIZES, rewrite, select


def sample(n):
    return {
        "rows": n,
        "cases": 7,
        "byte_equal": True,
        "samples_us": {"1": [1] * 9, "2": [3] * 9, "4": [2] * 9},
        "median_us": {"1": 1, "2": 3, "4": 2},
    }


class TestWaves(unittest.TestCase):
    def test_per_size(self):
        values = [sample(n) for n in SIZES]
        values[0]["samples_us"]["1"][-2:] = [3, 3]
        values[1]["samples_us"]["1"][-1] = 3

        def run(items):
            return select("\n".join(map(json.dumps, items)))

        self.assertEqual(run(values), dict.fromkeys(SIZES[1:], 1))
        for batch in (
            values[:-1],
            values + values,
            values[:-1] + [dict(values[-1], byte_equal=False)],
        ):
            with self.assertRaises(ValueError):
                run(batch)
        values[0]["median_us"]["1"] = 0
        with self.assertRaises(ValueError):
            run(values)

    def test_unsupported(self):
        for table in ({}, {33: 1}, {4: 8}):
            with self.assertRaisesRegex(ValueError, "admitted"):
                rewrite("", table)
