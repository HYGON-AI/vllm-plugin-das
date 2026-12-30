# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from decode_summary import write_report
from stage_decode_variants import AR6, BASE, update


class TestDecodeVariants(unittest.TestCase):
    def test_ar_rows(self):
        self.assertEqual(
            set(AR6) - set(BASE), {(m, n) for m in (6, 18, 36) for n in (1536, 3072)}
        )
        self.assertNotIn((24, 3072), AR6)
        self.assertNotIn((48, 1536), AR6)
        self.assertEqual(update(str(BASE), "model.py", "256k", 5), str(AR6))

    def test_draft_lengths(self):
        for k in (7, 9, 11):
            for b, bps in (("256k", 6915), ("1m", 6084)):
                line = 'spec["num_speculative_tokens"] == 5 and length == ' + str(
                    1 + 5 * bps / 10000
                )
                new = update(line, "replay_big.py", b, k)
                self.assertEqual(
                    new,
                    f'spec["num_speculative_tokens"] == {k} and length == {1 + k * bps / 10000}',
                )

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            update("wrong", "model.py", "1m", 7)
        with self.assertRaises(ValueError):
            update("wrong", "model.py", "256k", 6)

    def test_unstable_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data.md"
            write_report(
                [
                    ((0, 5, 1, 7.2), ["OK1"], "step1", [7.2, 7.2], ["C8"]),
                    ((0, 5, 2, 8.2), ["VOLATILE"], "step2", [8.0, 8.4], ["C8", "C9"]),
                    ((0, 7, 1, 6.3), ["EXP"], "step3", [6.32, 6.28], ["C8"]),
                ],
                out,
            )
            txt = out.read_text()
            self.assertIn("OK1", txt)
            self.assertNotIn("VOLATILE", txt)
            self.assertIn("step2", txt)
            self.assertGreater(txt.index("EXP"), txt.index("其他草稿"))
