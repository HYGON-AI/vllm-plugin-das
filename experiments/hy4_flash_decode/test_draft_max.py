# SPDX-License-Identifier: Apache-2.0
import struct
import unittest

from bench_draft_max import cases
from stage_draft_max import ROWS, patch, select


class TestDraftRank(unittest.TestCase):
    def test_signed_order(self):
        def key(x):
            raw = struct.unpack("<i", struct.pack("<f", x))[0]
            ab = raw & 0x7FFFFFFF
            if not ab:
                return 0
            if ab > 0x7F800000:
                return 0x7FFFFFFF
            return raw ^ 0x7FFFFFFF if raw < 0 else raw

        scores = [
            -float("inf"),
            -7.0,
            -0.8,
            -1.0e-36,
            0.0,
            1.0e-36,
            0.3,
            40.0,
            float("inf"),
            float("nan"),
        ]
        keys = list(map(key, scores))
        self.assertEqual(keys, sorted(set(keys)))
        self.assertGreater(keys[0], -2147483647)
        self.assertEqual(key(-0.0), key(0.0))
        self.assertEqual(key(-float("nan")), key(float("nan")))

    def make(self):
        rec = []
        for m in ROWS:
            raw = {f"tile{b}x{w}_pack{int(p)}": [100.0] * 9 for b, p, w in cases(m)}
            raw.update(partial=[12.0] * 9, full=[90.0] * 9)
            rec.append({"rows": m, "raw_us": raw, "checks": 16})
        return rec

    def test_only_stable_gains(self):
        r = self.make()
        r[0]["raw_us"]["tile512x1_pack0"] = [9.0] * 6 + [100.0] * 3
        r[1]["raw_us"]["tile512x1_pack0"] = [11.8] * 9
        r[2]["raw_us"]["tile512x1_pack0"] = [8.0] * 8 + [12.0] * 1
        self.assertEqual(
            select(r),
            {
                4: (512, False, 1),
                24: "partial",
                32: "partial",
                48: "partial",
                64: "partial",
            },
        )
        r[0]["checks"] = 0
        with self.assertRaises(ValueError):
            select(r)
        with self.assertRaises(ValueError):
            select(r[1:])
        r = self.make()
        r[0]["raw_us"]["partial"][0] = float("nan")
        with self.assertRaises(ValueError):
            select(r)

    def test_fallback(self):
        old = "def f():\n        if (use_head\n            and 1 <= hidden_states.shape[0] <= 16):\n            return reduce_top_tokens(head, hidden_states)\n        return default()\n"
        new = patch(old, {1: (512, False, 1), 32: "partial"})
        compile(new, "patched", "exec")
        self.assertIn("in (32,)", new)
        self.assertIn("return default()", new)
        with self.assertRaises(ValueError):
            patch(old, {})
