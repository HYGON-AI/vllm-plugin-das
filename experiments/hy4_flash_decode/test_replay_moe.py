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

    def test_cross_device(self):
        from compare_moe import compare

        def sample(times):
            return {
                "rows": 48,
                "lookup": 48,
                "baseline": PAIRS[0],
                "measurements": {
                    p: {
                        "rounds_us": [t] * 9,
                        "exact": True,
                        "ref": {"finite": True, "nrmse": 0.002},
                    }
                    for p, t in zip(PAIRS, times, strict=True)
                },
            }

        a = sample([10, 5, 8, 12])
        b = sample([20, 21, 19, 20])
        self.assertEqual(compare([a, b])["candidate"], PAIRS[2])
        b["measurements"][PAIRS[2]]["exact"] = False
        self.assertIsNone(compare([a, b])["candidate"])
        b["measurements"][PAIRS[1]]["rounds_us"][3] = float("nan")
        with self.assertRaises(ValueError):
            compare([a, b])

    def test_clear_wrapped(self):
        from functools import lru_cache, wraps

        from replay_moe import clear_lookup

        @lru_cache
        def inner(key):
            return key

        @wraps(inner)
        def outer(key):
            return inner(key)

        outer(2)
        self.assertEqual(inner.cache_info().currsize, 1)
        clear_lookup(outer)
        self.assertEqual(inner.cache_info().currsize, 0)

    def test_both_stage_lookups(self):
        from replay_moe import matched

        obs = [(11201101, 48), (21201101, 48)]
        self.assertTrue(matched(obs * 3, PAIRS[0], 48))
        for bad in ([], obs[:1], obs[::-1], obs + obs[:1], obs[:1] + [(21201101, 24)]):
            self.assertFalse(matched(bad, PAIRS[0], 48))

    def test_graph_stage(self):
        import shutil

        from stage_moe import REL, TABLE_SHA
        from stage_n384_graph import stage

        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "original"
            dest = Path(d) / "trial"
            folder = (src / REL).parent
            folder.mkdir(parents=True)
            shutil.copy(HERE / TABLE, folder / TABLE)
            shutil.copy(HERE / "stage_moe.py", folder / "hy4_n384.py")
            stage(src, dest)
            out = (dest / REL).parent
            with (out / TABLE).open() as f:
                new = list(csv.DictReader(f))
            with (folder / TABLE).open() as f:
                rows = list(csv.DictReader(f))
            changed = [r for a, r in zip(rows, new, strict=True) if a != r]
            self.assertEqual(len(changed), 1)
            self.assertEqual(changed[0]["token"], "48")
            self.assertEqual(changed[0]["sol_id"], PAIRS[1])
            self.assertIn(TABLE_SHA, (folder / "hy4_n384.py").read_text())
            self.assertNotIn(TABLE_SHA, (out / "hy4_n384.py").read_text())
            with self.assertRaises(ValueError):
                stage(src, dest)


class TrialWidthTests(unittest.TestCase):
    def test_n192(self):
        from replay_moe import TP8_PAIRS

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            keys = make_tables(p, TP8_PAIRS, 192)
            self.assertEqual(set(keys.values()), {TP8_PAIRS[0]})
            for pair in TP8_PAIRS:
                with (p / pair / TABLE).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertTrue(rows)
                self.assertEqual(
                    {(r["inter_dim"], r["time_us"], r["sol_id"]) for r in rows},
                    {("192", "", pair)},
                )
            with self.assertRaises(ValueError):
                make_tables(p, PAIRS, 192)

    def test_extra_modes(self):
        from replay_moe import CROSS

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            modes = PAIRS + CROSS
            keys = make_tables(p, modes)
            self.assertEqual(set(keys.values()), set(PAIRS))
            self.assertEqual({f.name for f in p.iterdir()}, set(modes))
