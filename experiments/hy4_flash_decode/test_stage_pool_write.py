# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_pool_write as trial


class TestPoolWrite(unittest.TestCase):
    def test_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a", Path(tmp) / "b"
            root = src / trial.ROOT
            root.mkdir(parents=True)
            raw = trial.ENTRY + "    return 123\n"
            (root / "indexpool_ops.py").write_text(raw)
            with self.assertRaises((ValueError, FileNotFoundError)):
                trial.stage(src, dst)
            self.assertFalse(dst.exists())
            with patch.object(trial, "check"):
                trial.stage(src, dst)
            self.assertEqual((root / "indexpool_ops.py").read_text(), raw)
            updated = (dst / trial.ROOT / "indexpool_ops.py").read_text()
            self.assertEqual(updated.replace(trial.BODY, ""), raw)
            self.assertTrue((dst / trial.ROOT / "_d_pool_write.py").is_file())
            with self.assertRaises(ValueError):
                trial.stage(src, dst)
