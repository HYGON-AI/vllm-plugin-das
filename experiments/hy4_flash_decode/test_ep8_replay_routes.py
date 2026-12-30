# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None

import ep8_replay_routes as e


def no_move(histogram, role, ep):
    assert len(histogram) == 41 and role == "d" and ep == 8
    return {"physical_to_logical_map": [list(range(512)) for _ in histogram]}, []


@unittest.skipIf(np is None, "Requires NumPy")
class TestHist(unittest.TestCase):
    def test_fit(self):
        counts = np.zeros((41, 48, 512), np.int32)
        counts[:, :, :16] = 8
        a, b = e.fit(counts, no_move)
        self.assertEqual(b["selected_from_training"], "tiles")
        self.assertEqual(b["held_out"]["tiles"]["routes"]["mean_step_peak"], 41 * 16)
        # No held-out row should influence selection.
        counts[:, 36:, :] = 0
        counts[:, 36:, 32:48] = 12
        alt, _ = e.fit(counts, no_move)
        self.assertEqual(alt, a)
        with self.assertRaises(ValueError):
            e.validate_rows([list(range(512))] * 40 + [[0] * 512])
        with self.assertRaises(ValueError):
            e.fit(counts[:, :30], no_move)

    def test_real_rank_checks(self):
        with TemporaryDirectory() as root:
            out = Path(root)
            for kind in ("counts", "steps", "padding", "ready"):
                (out / kind).mkdir()
            expected = 0
            for r in range(8):
                c = np.zeros((41, 10, 513), np.uint16)
                c[:, :, :1] = (8 - r) * 16
                c[:, :, 1:17] = r
                expected += int(c[:, :, 1:].sum())
                np.savez_compressed(
                    out / "steps" / f"rank_{r:02d}.npz", counts=c, iterations=10, rank=r
                )

                def publish(name, record, r=r):
                    record["rank"] = r
                    (out / name / f"rank_{r:02d}.json").write_text(json.dumps(record))

                publish(
                    "counts",
                    {
                        "counts": c[:, :, 1:].sum(1).tolist(),
                        "role": "d",
                        "model_type": "hy_v4_flash",
                    },
                )
                publish("padding", {"slots": c[:, :, 0].sum(1).tolist()})
                publish("ready", {"role": "d"})
            a, tot, h = e.read(out)
            self.assertEqual(int(a.sum()), expected)
            self.assertEqual(int(tot.sum()), expected)
            self.assertEqual(len(h), 64)
            path = out / "steps" / "rank_07.npz"
            c[0, 1, 1] += 1
            np.savez_compressed(path, counts=c, iterations=10, rank=7)
            with self.assertRaises(ValueError):
                e.read(out)
            path.unlink()
            with self.assertRaises(ValueError):
                e.read(out)

    def test_step_cost(self):
        # Load is balanced only after aggregating over both steps.
        counts = np.zeros((41, 2, 512), np.int32)
        counts[:, 0, :16] = 2
        counts[:, 1, 64:80] = 2
        m = e.metrics(counts, [list(range(512))] * 41)
        self.assertEqual(m["routes"]["mean_step_peak"], 32 * 41)
        self.assertEqual(m["splits64"]["mean_step_peak"], 16 * 41)
