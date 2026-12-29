# SPDX-License-Identifier: Apache-2.0
import csv
import tempfile
import unittest
from pathlib import Path

from replay_moe import HERE, PAIRS, TABLE, make_tables


class TableTests(unittest.TestCase):
    def test_candidate_isolation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            baseline = make_tables(root)
            self.assertEqual(baseline[48], "11203102+21203102")
            with (HERE / TABLE).open() as stream:
                rows = list(csv.DictReader(stream))
            for pair in PAIRS:
                with (root / pair / TABLE).open() as stream:
                    other = list(csv.DictReader(stream))
                self.assertEqual(
                    other, [{**r, "sol_id": pair, "time_us": ""} for r in rows]
                )
            with self.assertRaises(FileExistsError):
                make_tables(root)
