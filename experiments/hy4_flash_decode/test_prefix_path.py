# SPDX-License-Identifier: Apache-2.0
import unittest

from check_prefix_path import names, ratio, state


def snapshot(h, q, p):
    return dict(zip(((0, k) for k in names[:3]), (h, q, p), strict=True))


class TestPrefix(unittest.TestCase):
    def test_states(self):
        for h, mode in (
            (0, "cold"),
            (1, "partial"),
            (998, "partial"),
            (999, "full"),
            (1000, "full"),
        ):
            result = ratio(snapshot(41, 99, 1), snapshot(41 + h, 1099, 1), 1000)
            self.assertAlmostEqual(result, h / 1000)
            self.assertEqual(state(result), mode)

    def test_contamination(self):
        for row in ((1, 10, 1), (1, 11, 0), (11, 10, 0), (-1, 10, 0), (0, 0, 0)):
            with self.assertRaises(ValueError):
                ratio(snapshot(0, 0, 0), snapshot(*row), 10)
        with self.assertRaises(ValueError):
            state(float("nan"))
