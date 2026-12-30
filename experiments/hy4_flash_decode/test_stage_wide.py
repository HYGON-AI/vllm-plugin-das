# SPDX-License-Identifier: Apache-2.0
"""Ensure narrow plans, untuned rows, stale checks and mismatched ABIs do not mix."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from stage_d8_peer import LIB
from stage_d8_tuned import select
from stage_mega94 import NEW, OLD_CHECKS, patch
from stage_tp_large import approved_h16, get_rules, make_binding
from tp_wide_gemm import WIDE


class WideTests(unittest.TestCase):
    def test_qualification(self):
        valid = {
            "m": 192,
            "n": 512,
            "k": 3072,
            "op": "router",
            "exact": True,
            "layers": 41,
            "checks": 164,
            "old": 23,
            "new": 18,
            "solution": 1,
            "layout": "NN",
        }
        self.assertFalse(select([valid], WIDE))
        for bad in [
            {"exact": False},
            {"m": 380},
            {"m": 192.0},
            {"solution": True},
            {"checks": 163},
            {"old": 18.6},
            {"n": 1536},
            {"new": float("nan")},
            {"new": -3},
        ]:
            self.assertFalse(select([dict(valid, **bad)], WIDE, max_rows=384))
        self.assertEqual(
            select([valid], WIDE, max_rows=384), {("router", 192): (512, 3072, "NN", 1)}
        )
        with self.assertRaises(ValueError):
            select([valid], WIDE, max_rows=1024)
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "ret144.log").write_text("LOCAL_END 192\n")
            with self.assertRaises(ValueError):
                get_rules(Path(root))

    def test_h16(self):
        base = [
            {
                "m": m,
                "n": n,
                "stride": 2015232,
                "match": True,
                "checks": [
                    {"case": t, "tokens": 0, "rows": 0}
                    for t in ("ties", "uniform", "ragged0", "ragged1", "ragged2")
                ],
                "before_us": 123.0,
                "after_us": 121.0,
            }
            for m in (198, 240, 288, 384)
            for n in (65536, 81920)
        ]
        approved_h16(base)
        for bad in [
            {"stride": 8448},
            {"match": False},
            {"n": 0},
            {"checks": []},
            {"before_us": 120},
        ]:
            with self.assertRaises(ValueError):
                approved_h16([dict(base[0], **bad)] + base[1:])
        changed = deepcopy(base)
        changed[3]["checks"][1]["tokens"] = 1
        for bad in (changed, base[1:], base + [base[0]]):
            with self.assertRaises(ValueError):
                approved_h16(bad)

    def test_separate_handles(self):
        s = "from .roc80 import call\ndef f(m):\n    result=call(x,weight,n,k,layout,idx)\n    return result"
        patched = make_binding(s)
        compile(patched, "bind", "exec")
        self.assertIn("wide_call if m>128 else call", patched)
        with self.assertRaises(ValueError):
            make_binding(patched)


class Mls(unittest.TestCase):
    def test_pinned_abi(self):
        old, new = Path("/old"), Path("/new")
        src = f"""class A:
    def init(self):
        from deepgemm.mega import _C
        assert _C.__file__ == {str(old / LIB)!r}
        if n:
            checks=torch.ones(2,dtype=torch.int32,device=x.device)
            prepare(checks)
{OLD_CHECKS}
"""
        text = patch(src, old, new)
        compile(text, "d94", "exec")
        self.assertIn(NEW, text)
        self.assertIn("hy41_combined_checks94", text)
        self.assertEqual(text.count("torch._assert_async"), 1)
        self.assertLess(
            text.index("prepare(checks)"), text.index("torch._assert_async")
        )
        self.assertNotIn(str(old / LIB), text)
        with self.assertRaises(ValueError):
            patch(src.replace(OLD_CHECKS, ""), old, new)


if __name__ == "__main__":
    unittest.main()
