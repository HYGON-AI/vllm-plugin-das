# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from draft_yield import summarize


class YieldTests(unittest.TestCase):
    def test_delta(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)

            def snap(label, values):
                lines = []
                for engine in range(2):
                    for col, n in zip(
                        ("drafts", "draft_tokens", "accepted_tokens", 0, 1),
                        values,
                        strict=True,
                    ):
                        key = col if isinstance(col, str) else "accepted_tokens_per_pos"
                        pos = "" if isinstance(col, str) else f',position="{col}"'
                        lines.append(
                            f'vllm:spec_decode_num_{key}_total{{engine="{engine}"{pos}}} {float(n)}'
                        )
                f = folder / (label + ".txt")
                f.write_text("\n".join(lines))
                return f

            snap("r_before", [3, 6, 4, 2, 2])
            f = snap("r_after", [13, 26, 12, 8, 4])
            out = summarize([f], 2, 2)
            self.assertEqual(out["drafts"], 20)
            self.assertEqual(out["accepted_by_position"], [12, 4])
            self.assertAlmostEqual(out["break_even_step_reduction_fraction"][1], 2 / 18)
            for args in (([f], 1, 2), ([f], 2, 3), ([f, f], 2, 2)):
                with self.assertRaises(ValueError):
                    summarize(*args)
            for values in (
                [2, 4, 2, 1, 1],
                [13, 26, 12, 4, 8],
                [13, 26, 13, 8, 4],
                [13, 25, 12, 8, 4],
            ):
                snap("r_after", values)
                with self.assertRaises(ValueError):
                    summarize([f], 2, 2)

            snap("r_after", [13, 20, 12, 8, 4])
            adaptive = summarize([f], 2, 2, adaptive=True)
            self.assertEqual(adaptive["submitted"], 28)
            self.assertEqual(adaptive["omitted_slots"], 12)
            self.assertEqual(adaptive["mean_width"], 1.4)
            self.assertNotIn("break_even_step_reduction_fraction", adaptive)
            for count in (13, 27):
                snap("r_after", [13, count, 12, 8, 4])
                with self.assertRaises(ValueError):
                    summarize([f], 2, 2, adaptive=True)
