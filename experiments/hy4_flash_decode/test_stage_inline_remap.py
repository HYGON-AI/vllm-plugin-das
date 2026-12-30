# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

from stage_inline_remap import eligible, rewrite


class RemapTest(unittest.TestCase):
    def test_fallback(self):
        class HostGroup(NS):
            pass

        params = [
            NS(num_layers=1),
            NS,
            0,
            32,
            NS(num_actual_tokens=32, num_decode_tokens=32),
            1,
            True,
        ]
        self.assertTrue(eligible(*params))
        for i, v in [
            (0, NS(num_layers=2)),
            (0, HostGroup(num_layers=1)),
            (0, None),
            (2, 1),
            (3, 0),
            (3, 33),
            (4, NS(num_actual_tokens=32, num_decode_tokens=31)),
            (5, 2),
            (6, False),
        ]:
            bad = params.copy()
            bad[i] = v
            self.assertFalse(eligible(*bad))

    def test_insertion(self):
        src = "class FlashSparseImpl(CoreSinkImpl):\n    pass\n"
        out = rewrite(src)
        self.assertIn("def _inline_eligible(", out)
        self.assertIn("super()._convert_logical_to_physical_topk", out)
        with self.assertRaises(ValueError):
            rewrite(out)
