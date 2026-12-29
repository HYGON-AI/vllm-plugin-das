# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from stage_routes import qualified, rewrite


class TestAdmission(unittest.TestCase):
    def test_probe(self):
        samples = [
            {
                "rows": n,
                "byte_equal": True,
                "rejected_invalid": 3,
                "samples_us": [[22] * 9, [9] * 9],
                "median_us": [22, 9],
            }
            for n in (1, 4, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128)
        ]

        def check(rows):
            qualified("\n".join(map(json.dumps, rows)))

        check(samples)
        for bad in (
            samples[1:],
            samples + samples,
            samples[:-1] + [dict(samples[-1], byte_equal=False)],
            samples[:-1]
            + [dict(samples[-1], samples_us=[[22] * 9, [22] * 9], median_us=[22, 22])],
        ):
            with self.assertRaises(ValueError):
                check(bad)

    def test_unexpected(self):
        with self.assertRaises(ValueError):
            rewrite("pass")
