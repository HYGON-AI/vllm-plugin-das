# SPDX-License-Identifier: Apache-2.0
import unittest
from importlib.util import find_spec

from verify_ep8_vocab import recover, top_pair


@unittest.skipUnless(find_spec("torch"), "PyTorch needed for FP32 ties")
class GatherTest(unittest.TestCase):
    def test_ties(self):
        import torch as t

        t.manual_seed(1223)
        for parts in (2, 4, 8):
            for m in (1, 2, 4, 6, 8):
                w = 39
                x = t.randn((m * parts, w * parts))
                x[::3] = 0
                x[1::3, 1::w] = 10
                x[2::3, -1] = 99
                values = t.stack([top_pair(t, z) for z in x.chunk(parts, 1)])
                ids = t.cat([recover(t, values, i, w) for i in range(parts)])
                self.assertTrue(t.equal(ids, x.argmax(-1)))

    def test_bad(self):
        import torch as t

        x = t.zeros((4, 8, 2))
        for v, r, w in (
            (x, 4, 16),
            (x, -1, 16),
            (x, 1, 1 << 24),
            (x[:, :7, :], 2, 16),
            (x.half(), 2, 16),
            (x[:3], 2, 16),
        ):
            with self.assertRaises(ValueError):
                recover(t, v, r, w)
