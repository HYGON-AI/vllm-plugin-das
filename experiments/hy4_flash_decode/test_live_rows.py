# SPDX-License-Identifier: Apache-2.0
"""Check the mapping used to gate EP dispatch for real and padded TP rows."""

import unittest

from stage_live_rows import COUNTS


class RowMask(unittest.TestCase):
    def test_even_and_odd(self):
        ns = {}
        exec(COUNTS, ns)  # noqa: S102 - isolated local source template
        f = ns["live_rows"]
        for padded in range(129):
            size = (padded + 1) // 2
            for real in range(padded + 1):
                rows = [f(real, padded, rank) for rank in (0, 1)]
                self.assertEqual(sum(rows), real)
                ranges = [
                    rank * size + i for rank, n in enumerate(rows) for i in range(n)
                ]
                self.assertEqual(ranges, list(range(real)))

    def test_invalid(self):
        ns = {}
        exec(COUNTS, ns)  # noqa: S102 - isolated local source template
        for data in [(1, 0, 0), (-1, 1, 0), (1, 129, 1), (1, 2, 2)]:
            with self.assertRaises(ValueError):
                ns["live_rows"](*data)
