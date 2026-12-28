# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
import unittest

from results import repeat_check


class RepeatTest(unittest.TestCase):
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
