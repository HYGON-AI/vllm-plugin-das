# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

from results import DEFAULT_TIERS, DATA, plan, repeat_check


class RepeatTest(unittest.TestCase):
    def test_extended_inputs(self):
        self.assertEqual(DEFAULT_TIERS['256k'], (24, 30))
        self.assertEqual(next(plan([24])), ('warm', 24, 0, 80))
        rows = list(plan([34, 36]))
        self.assertEqual(rows[0], ('warm_edge', 34, 0, 80))
        self.assertEqual([n for _, _, _, n in rows], [80, 340, 340, 360, 360])
        self.assertEqual(len({DATA['256k'][k][1] for k, *_ in rows}), 5)
        self.assertEqual(list(plan([38])), [('warm_edge', 38, 0, 80),
                                           ('c38_r1', 38, 1, 380), ('c38_r2', 38, 2, 380)])
        self.assertEqual(len({DATA['256k'][k][1] for k, *_ in plan([34, 36, 38])}), 7)
        for c in (36, 38):
            with self.assertRaises(ValueError):
                list(plan([24, c]))

    def test_qpm_ttft_and_extra_guard(self):
        kit = SimpleNamespace(PROTO=dict(disp_warn=.01, disp_fail=.03),
                              spread=lambda x: (max(x) - min(x)) / (sum(x) / len(x)))
        for key in ('mean_ttft_ms', 'qpm', 'input_tpm'):
            for gap, expected in [(1,'PASS'), (2,'WARN'), (3,'WARN'), (4,'FAIL')]:
                a = dict(mean_ttft_ms=100., qpm=100., input_tpm=100.)
                b = a.copy()
                a[key] -= gap / 2
                b[key] += gap / 2
                spreads, verdict = repeat_check(kit, [a,b])
                self.assertAlmostEqual(spreads[key], gap / 100)
                self.assertEqual(verdict, 'PASS' if key == 'input_tpm' else expected)


if __name__ == '__main__':
    unittest.main()
