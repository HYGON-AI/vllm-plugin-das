# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_top511 as t


def trial():
    return [
        {
            "top511": t.REF,
            "byte_equal": True,
            "rows": n,
            "width": w,
            "cases": 10,
            "us": {"base": [10] * 9, "w1": [7] * 9, "w2": [8] * 9, "w4": [9] * 9},
        }
        for n in t.DIMS
        for w in t.WIDTHS
    ]


def dump(rows):
    return "\n".join(map(json.dumps, rows))


class TestTop511(unittest.TestCase):
    def test_fallback(self):
        rows = trial()
        rows[0]["us"]["w1"][:2] = [11, 11]
        self.assertEqual(t.choose(dump(rows))[4], 2)
        for k in t.TAGS[1:]:
            rows[0]["us"][k] = [11] * 9
        self.assertNotIn(4, t.choose(dump(rows)))

    def test_guard(self):
        a = trial()
        for bad in (a[:-1], a + a[:1]):
            with self.assertRaises(ValueError):
                t.choose(dump(bad))
        a[0]["byte_equal"] = False
        with self.assertRaises(ValueError):
            t.choose(dump(a))
        a = trial()
        a[0]["us"]["base"][0] = float("nan")
        with self.assertRaises(ValueError):
            t.choose(dump(a))

    def test_isolated_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "src"
            dest = root / "out"
            ref = src / t.SRC
            ref.parent.mkdir(parents=True)
            template = (
                "@triton.jit\ndef _indexpool_top511_output():\n"
                + t.START
                + "\n"
                + t.END
                + "\ndef _indexpool_supported_device():\n"
                + t.CALL
                + "\n"
            )
            ref.write_text(template)
            with self.assertRaises(ValueError):
                t.code(ref)
            with patch.object(t, "REF", hashlib.sha256(ref.read_bytes()).hexdigest()):
                log = root / "probe.log"
                log.write_text(dump(trial()))
                t.stage(src, dest, log)
                edited = (dest / t.SRC).read_text()
                self.assertEqual(ref.read_text(), template)
                self.assertEqual(edited.count(t.START), 1)
                self.assertEqual(edited.count("worst = tl.min"), 1)
                self.assertIn("_d_top511_output[(rows,)]", edited)
                with self.assertRaises(ValueError):
                    t.stage(src, dest, log)
