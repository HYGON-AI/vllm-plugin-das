# SPDX-License-Identifier: Apache-2.0
import unittest
from copy import deepcopy

from probe_fill_offset import summarize


class TestOffset(unittest.TestCase):
    def setUp(self):
        def event(n):
            return {
                "prompt_sha256": "a",
                "prompt_tokens": 103521,
                "tokens": [7] * n,
                "scores": [{"chosen_gap": 0, "margin": 1}] * n,
            }

        base = {
            "fill": event(1),
            "replay": event(32),
            "repeat": event(32),
            "pc": [0.9991, 0.9991],
            "leader_tokens": 0,
        }
        self.rows = [
            base,
            dict(deepcopy(base), leader_tokens=8289, start=0.35, leader_end=2, end=40),
        ]

    def test_index(self):
        self.rows[1]["replay"]["tokens"][1] = 3
        self.rows[1]["fill"]["tokens"][0] = 2
        result = summarize(self.rows)[1]
        self.assertEqual(
            (result["leader_mod_512"], result["first_diff"], result["repeat_diff"]),
            (97, 2, 2),
        )
        self.assertFalse(result["cold_hot_match"])

    def test_guard(self):
        for key, val in (("start", 2), ("end", 1)):
            with self.assertRaises(ValueError):
                summarize([self.rows[0], dict(self.rows[1], **{key: val})])
        self.rows[1]["repeat"]["prompt_sha256"] = "b"
        with self.assertRaises(ValueError):
            summarize(self.rows)
