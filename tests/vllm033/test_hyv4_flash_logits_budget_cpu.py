# SPDX-License-Identifier: Apache-2.0
"""Temporary-logit allocation bounds: no device or framework imports."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/indexpool_logits_budget.py")
spec = importlib.util.spec_from_file_location("hy4_logits_budget", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LogitsBudgetTest(unittest.TestCase):
    def test_allocation_bounds_and_caller_budget(self):
        for mib in (128, 256, 512):
            with patch.dict(os.environ, {"HCU_HY4_FLASH_DG_MQA_LOGITS_MIB":str(mib)}):
                for width in (64, 25920, 76672, 81920):
                    for requested in (1, 128, 8192):
                        with self.subTest(mib=mib, width=width, requested=requested):
                            rows = module.bounded_logits_chunk(width, requested)
                            self.assertLessEqual(rows, requested)
                            self.assertLessEqual(rows*width*4, mib << 20)
                            if rows < requested:
                                self.assertGreater((rows+1)*width*4, mib << 20)

    def test_default_preserves_old_bound(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(module.logits_limit_mib(), 128)
            self.assertEqual(module.bounded_logits_chunk(76672, 8192), (1 << 25)//76672)

    def test_invalid_policy_or_shapes_are_rejected(self):
        for value in ("0", "129", "1024", "-1", "nan", "512.0"):
            with self.subTest(value=value), patch.dict(os.environ, {"HCU_HY4_FLASH_DG_MQA_LOGITS_MIB":value}):
                with self.assertRaises(ValueError):
                    module.bounded_logits_chunk(76672, 1024)
        for width, rows in ((0, 1), (81984, 1), (65, 1), (64, 0), (64, -1)):
            with self.subTest(width=width, rows=rows), self.assertRaises(ValueError):
                module.bounded_logits_chunk(width, rows)


if __name__ == "__main__":
    unittest.main()
