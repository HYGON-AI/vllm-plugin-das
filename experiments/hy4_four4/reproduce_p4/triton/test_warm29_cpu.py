# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -S -B -m unittest test_warm29_cpu.py (no accelerator)."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from check_warm29 import compare, expected_keys
from warm29 import plan


def fake_report(root, use_ihc29):
    rows = []
    for key, (name, dtype, args, _) in enumerate(plan(use_ihc29)):
        rows.append(dict(name=name, pointers=dtype, args=args, hash=str(key)))
    return dict(summary=dict(cache=str(root), keys=len(rows), cuda_initialized=False),
                manifest=rows, complete=True)


class Warm29(unittest.TestCase):
    def test_batch_coverage(self):
        regular = list(plan(False))
        self.assertEqual(len(regular), 90)
        self.assertEqual(regular, list(plan(True))[:-1])
        prefix = [args for k, _, args, _ in regular if k == "_group_prefix"]
        self.assertEqual(prefix, [(b, 4, 1 << (b - 1).bit_length()) for b in range(1, 17)])
        gather = Counter((args[0], ptr[2]) for k, ptr, args, _ in regular if k == "_gather_groups")
        self.assertEqual(gather, Counter((b, code) for b in range(1, 17) for code in "fF"))
        query = [args[0] for k, _, args, _ in regular if k == "_query_metadata"]
        self.assertEqual(query, list(range(1, 33)))

    def test_tail_coverage(self):
        hot = list(plan(True))
        pre = {(args[0] % 16 == 0, *args[-2:]) for k, _, args, _ in hot
               if k == "_pre_stage1_gemm_mix"}
        post = {(args[0] % 16 == 0, *args[-2:]) for k, _, args, _ in hot
                if k == "_post_pre_stage1_gemm_mix"}
        opt = {(args[0] % 16 == 0, *args[-2:]) for k, _, args, _ in hot
               if k == "_ihc29_post_pre"}
        for n in range(1024, 10241):
            tile = (16, 128) if n < 2048 else (64, 128) if n < 4096 else (64, 64)
            self.assertIn((n % 16 == 0, *tile), pre)
            self.assertIn((n % 16 == 0, 16 if n < 4096 else 32, 128), post)
            if n in (10218, 10220, 10222):
                self.assertIn((n % 16 == 0, 32, 16), opt)

    def test_report_guard(self):
        for use_ihc29 in (False, True):
            report = fake_report("/", use_ihc29)
            self.assertEqual(len(expected_keys(report)), 91 if use_ihc29 else 90)
            report["manifest"][1]["hash"] = "0"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                expected_keys(report)
            report["summary"]["cuda_initialized"] = True
            with self.assertRaisesRegex(ValueError, "CPU"):
                expected_keys(report)

    def test_additional_and_missing(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            cache = Path(tmp)
            report = fake_report(cache, True)
            for row in report["manifest"]:
                p = cache / row["hash"] / (row["name"] + ".json")
                p.parent.mkdir()
                p.write_text(json.dumps(row))
                p.with_suffix(".hsaco").write_bytes(b"test")
            self.assertTrue(compare(report)["unchanged"])
            p.write_text(json.dumps(dict(hash="new")))
            delta = compare(report)
            self.assertEqual(delta["additional"], [("_ihc29_post_pre", "new")])
            self.assertEqual(delta["missing"], [("_ihc29_post_pre", "90")])
            self.assertFalse(delta["unchanged"])
            p.with_suffix(".hsaco").unlink()
            with self.assertRaisesRegex(ValueError, "binary"):
                compare(report)


if __name__ == "__main__":
    unittest.main()
