# SPDX-License-Identifier: Apache-2.0
import unittest
from copy import deepcopy

from probe_fill_order import summarize


class OrderTest(unittest.TestCase):
    def test_which_prompt(self):
        sample = {
            "prompt_tokens": 103520,
            "prompt_sha256": "a",
            "tokens": [9] * 32,
            "scores": [{"margin": 0.6}] * 32,
        }
        row = {
            "fill": dict(sample, tokens=[9]),
            "replay": sample,
            "repeat": sample,
            "pc": [0.9995] * 2,
            "start": 1,
            "end": 2,
        }
        groups = [[deepcopy(row) for _ in range(3)] for _ in range(3)]
        groups[1][2]["replay"]["tokens"][2] = 7
        out = summarize(groups)
        self.assertEqual(out[2]["forward"]["first_diff_one_based"], 3)
        self.assertIsNone(out[2]["reverse"]["first_diff_one_based"])
        groups[0][1]["fill"]["prompt_sha256"] = "other"
        with self.assertRaises(ValueError):
            summarize(groups)
