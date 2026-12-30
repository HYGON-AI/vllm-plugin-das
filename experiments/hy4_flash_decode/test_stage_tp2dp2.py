# SPDX-License-Identifier: Apache-2.0
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_tp2dp2 as trial


class TestFourDeviceMoE(unittest.TestCase):
    def test_dp2_tp2_retains_etp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tp4"
            destination = Path(tmp) / "dp2tp2"
            base = source / trial.BASE
            base.mkdir(parents=True)
            sample = {
                trial.IHC: b"shape = (4, 1, 1, 1, 1)",
                trial.AIT: b"from .hy4_n384 import install",
                trial.OLD: b"width=384",
                trial.TABLE: b"384,fixture",
            }
            for name, content in sample.items():
                (base / name).write_bytes(content)
            with patch.dict(
                trial.PINS,
                {
                    name: hashlib.sha256(content).hexdigest()
                    for name, content in sample.items()
                },
            ):
                trial.stage(source, destination)
                target = destination / trial.BASE
                self.assertIn("(2, 2, 1, 1, 1)", (target / trial.IHC).read_text())
                self.assertFalse((target / trial.NEW).exists())
                for name in (trial.OLD, trial.AIT, trial.TABLE):
                    self.assertEqual((target / name).read_bytes(), sample[name])
                (base / trial.TABLE).write_bytes(b"768,wrong")
                with self.assertRaisesRegex(RuntimeError, "Requalify"):
                    trial.stage(source, Path(tmp) / "wrong")
