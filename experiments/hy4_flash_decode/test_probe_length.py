# SPDX-License-Identifier: Apache-2.0
import unittest
from copy import deepcopy

from probe_length import compare, make_prompt


def record():
    return {
        "lines": 80,
        "prompt_tokens": 572,
        "sha": "a",
        "tokens": list(range(12)),
        "pc": 0.0,
        "scores": [
            {"top": [[i, -0.1], [i + 1, -3.0]], "chosen_gap": 0.0, "margin": 2.9}
            for i in range(12)
        ],
    }


class TestLength(unittest.TestCase):
    def test_prefix_only(self):
        self.assertEqual(make_prompt(128), make_prompt(128))
        a = record()
        b = deepcopy(a)
        self.assertIsNone(compare(a, b)["first_diff"])
        b["tokens"][2] = 99
        b["scores"][2]["top"][0] = [99, -0.3]
        b["scores"][3]["top"][0][1] = -2.0
        stats = compare(a, b)
        self.assertEqual(stats["first_diff"], 2)
        self.assertAlmostEqual(stats["max_top_logprob_delta_equal_prefix"], 0.2)

    def test_reject(self):
        for key, bad in [("pc", 0.1), ("sha", "b"), ("tokens", [1]), ("scores", [])]:
            a = record()
            b = deepcopy(a)
            b[key] = bad
            with self.assertRaises(ValueError):
                compare(a, b)
        a = record()
        a["scores"][2]["chosen_gap"] = 0.2
        with self.assertRaises(ValueError):
            compare(a, record())
