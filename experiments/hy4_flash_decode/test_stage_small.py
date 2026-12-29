# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from stage_small import stage, table


class TestSmallTrials(unittest.TestCase):
    def test_table_identity(self):
        for n in (192, 768, 1536):
            self.assertEqual(table(n).name, f"n{n}.csv")

    def test_fresh_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for tp in (1, 2, 4, 8):
                with self.assertRaises(ValueError):
                    stage(path, path / "child", tp)
