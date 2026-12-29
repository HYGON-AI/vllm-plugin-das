# SPDX-License-Identifier: Apache-2.0
import unittest

from audit import names
from check_reuse import delta


class TestReuse(unittest.TestCase):
    def test_salted(self):
        def counts(h, q, p):
            return {(0, k): v for k, v in zip(names[:3], (h, q, p))}

        a = counts(100, 200, 0)
        self.assertEqual(delta(a, counts(100, 10200, 0), 10000, True), 0)
        self.assertEqual(delta(a, counts(10099, 10200, 0), 10000, False), 0.9999)
        for after, cold in (
            (counts(101, 10200, 0), True),
            (counts(100, 10200, 0), False),
            (counts(10100, 10201, 0), False),
            (counts(10100, 10200, 1), False),
        ):
            with self.assertRaises(RuntimeError):
                delta(a, after, 10000, cold)
