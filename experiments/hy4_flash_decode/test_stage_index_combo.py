# SPDX-License-Identifier: Apache-2.0
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import stage_index_combo as combo
import stage_pool_write as pool
import stage_score_pack as score
from stage_ihc import ROOT


def hashes(d):
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (d / ROOT).glob("*.py")
    }


class TestCombo(unittest.TestCase):
    def test_equivalent_to_disjoint_edits(self):
        with TemporaryDirectory() as td:
            src, a, b, both = (
                Path(td).resolve() / x for x in ("src", "a", "b", "both")
            )
            m = src / ROOT
            m.mkdir(parents=True)
            (m / "indexpool_ops.py").write_text(pool.ENTRY + "    pass\n")
            (m / score.MODEL).write_text(
                "def run():\n    if True:\n"
                + score.BEGIN
                + "\n        weights = "
                + score.PROJ
                + ".float()\n"
                + score.END
                + "\n        for begin in range(2):\n"
                + score.META
            )
            for f in pool.PINS:
                (m / f).touch()
            before = hashes(src)
            with patch.dict(pool.PINS, before):
                pool.stage(src, a)
                score.stage(src, b)
                combo.stage(src, both)
                left, right = (
                    {k: v for k, v in hashes(d).items() if before.get(k) != v}
                    for d in (a, b)
                )
                self.assertFalse(left.keys() & right.keys())
                self.assertEqual(hashes(both), before | left | right)
                self.assertEqual(hashes(src), before)
                with self.assertRaises(ValueError):
                    combo.stage(src, both)
                (m / "_d_rope.py").write_text("# drift")
                with self.assertRaisesRegex(ValueError, "Requalify"):
                    combo.stage(src, src.parent / "bad")
                self.assertFalse((src.parent / "bad").exists())
