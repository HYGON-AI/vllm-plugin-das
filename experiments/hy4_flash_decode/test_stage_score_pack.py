# SPDX-License-Identifier: Apache-2.0
import unittest

import stage_score_pack as pack


class TestStageScorePack(unittest.TestCase):
    def test_rewrite(self):
        src = (
            "def run():\n    if True:\n"
            + pack.BEGIN
            + "\n        weights = "
            + pack.PROJ
            + ".float()\n"
            + pack.END
            + "\n        for begin in range(2):\n"
            + pack.META
        )
        text = pack.rewrite(src)
        compile(text, "pack", "exec")
        self.assertEqual(text.count(pack.PROJ), 1)
        self.assertIn("not use_aiter", text)
        self.assertIn("width * tokens <= self.logits_budget", text)
        self.assertIn("km.pcp is None", text)
        self.assertIn("score_table[owner[begin:end]]", text)
        with self.assertRaises(ValueError):
            pack.rewrite(src + pack.META)
