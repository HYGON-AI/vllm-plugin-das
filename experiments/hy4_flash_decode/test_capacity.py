# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from replay import check_capacity


class TestCapacity(unittest.TestCase):
    def test_1m(self):
        for tiers, n, kv, ok in [
            ([4, 8], 80, 1705661, False),
            ([4], 40, 1705661, True),
            ([8], 80, 2264824, True),
            ([16], 160, 3694458, True),
            ([16], 160, 1705661, False),
            ([4], 40, None, False),
            ([8], 80, 1945860, True),
            ([8], 80, 1945859, False),
        ]:
            with (
                self.subTest(tiers=tiers, kv=kv),
                tempfile.TemporaryDirectory() as root,
            ):
                a = SimpleNamespace(
                    tiers=tiers,
                    datasets="/datasets",
                    log="log",
                    out=Path(root),
                    bucket="1m",
                )
                kit = SimpleNamespace(
                    d_fill_n=lambda tiers, path, n=n: n,
                    server_kv_tokens=lambda path, kv=kv: kv,
                    PROTO={
                        "prefix_tokens": 288912,
                        "suffix_tokens": 17776,
                        "kv_margin": 1.05,
                    },
                )
                if ok:
                    check_capacity(a, kit)
                else:
                    with self.assertRaisesRegex(RuntimeError, "C11/C12"):
                        check_capacity(a, kit)
                row = json.loads((a.out / "capacity_preflight.json").read_text())
                self.assertEqual(row["passed"], ok)
                self.assertEqual(row["concurrency"], max(tiers))
                self.assertEqual(row["fill"], n)
