# SPDX-License-Identifier: Apache-2.0
import unittest

from audit_cache_history import compare


class TestHistory(unittest.TestCase):
    def test_isolate_differences(self):
        a = {
            "tokens": [1] * 32,
            "prompt_tokens": 103000,
            "prompt_sha256": "a",
            "scores": [{"chosen_gap": 0, "margin": 1.25}] * 32,
        }
        b = dict(a, tokens=[1, 2] + [1] * 30)
        pc = [0, 0.9995, 0.9995] * 2
        row = compare([a, a], [a, a], [b] * 6, pc)
        self.assertTrue(row["ordinary_repeat_ok"] and row["isolated_repeat_ok"])
        self.assertEqual(row["first_difference_one_based"], 2)
        self.assertFalse(compare([a, b], [a, a], [b] * 6, pc)["ordinary_repeat_ok"])
        with self.assertRaises(ValueError):
            compare([a, a], [a, a], [b] * 6, pc[::-1])
        with self.assertRaises(ValueError):
            compare([a, a], [a, a], [dict(b, prompt_sha256="b")] * 6, pc)
