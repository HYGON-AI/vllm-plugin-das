# SPDX-License-Identifier: Apache-2.0
import unittest

from audit_greedy import analyze


class TestGreedy(unittest.TestCase):
    def test_distinct_failures(self):
        ref = {
            "tokens": [3, 4],
            "scores": [
                {"margin": 1, "chosen_gap": 0},
                {"margin": 0.2, "chosen_gap": 0},
            ],
            "prompt_tokens": 11,
            "prompt_sha256": "x",
        }
        other = {**ref, "tokens": [3, 5]}
        out = analyze(ref, [other] * 4)
        self.assertTrue(out["repeat_match"])
        self.assertFalse(out["reference_match"])
        self.assertEqual(out["reference_margin_at_diff"], [0.2] * 4)
        out = analyze(ref, [ref, other, ref, other])
        self.assertEqual(out["first_repeat_diff"], 1)
        self.assertEqual(out["repeat_margins_at_diff"], [0.2, 0.2])
        for change in ({"prompt_sha256": "other"}, {"scores": []}, {"tokens": [3]}):
            with self.assertRaises(ValueError):
                analyze(ref, [ref] * 3 + [{**ref, **change}])
