# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from unittest.mock import Mock, patch

from stage_shared_long import adapt, enable
from stage_wide_ar import COVER384
from stage_wide_ar import patch as rewrite


class TestExtraAR(unittest.TestCase):
    def setUp(self):
        self.before = (
            "        install_ar(vllm_config, ((6, 1536), (192, 3072), (384, 3072)), 4)"
        )
        self.log = Mock()
        self.log.read_text.return_value = json.dumps(
            {
                "world": 4,
                "dispatch": {"mode": "off", "max_bytes": 67108864, "transport": "ipc"},
            }
        )

    @patch("stage_wide_ar.select", return_value=((6, 3072), (192, 1536), (384, 1536)))
    def test_only_requalified_rows(self, select):
        after = rewrite(self.before, self.log, shapes=COVER384, only_above=192)
        select.assert_called_once_with(self.log, 4, shapes=COVER384)
        self.assertEqual(
            after,
            "        install_ar(vllm_config, ((6, 1536), (192, 3072), (384, 1536)), 4)",
        )
        self.assertEqual(len(COVER384), 40)

    @patch("stage_wide_ar.select", return_value=((6, 3072),))
    def test_no_new_shapes(self, _):
        with self.assertRaisesRegex(ValueError, "No verified extension"):
            rewrite(self.before, self.log, shapes=COVER384, only_above=192)

    def test_no_runtime_drift(self):
        self.log.read_text.return_value = self.log.read_text.return_value.replace(
            '"off"', '"ll128"'
        )
        with self.assertRaisesRegex(ValueError, "requalify"):
            rewrite(self.before, self.log, shapes=COVER384, only_above=192)


class TestLongReplay(unittest.TestCase):
    def test_only_rate_and_length(self):
        src = '"num_speculative_tokens": 5, "synthetic_acceptance_length": 4.4575,\n        "--max-model-len",\n        "262144",\n        "--enable-prefix-caching",'
        self.assertEqual(
            adapt(src), src.replace("4.4575", "4.042").replace("262144", "327680")
        )
        for bad in (
            src + src,
            adapt(src),
            src.replace("4.4575", "4.0"),
            src.replace("262144", "327680"),
        ):
            with self.assertRaises(ValueError):
                adapt(bad)

    def test_opt_in(self):
        base = 'env.update(HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY="1",HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1")'
        self.assertIn('VLLM_HCU_USE_CUSTOM_OPS="1"', enable(base))
        for bad in (
            enable(base),
            base + base,
            base.replace('LOCAL_SUM="1"', 'LOCAL_SUM="0"'),
        ):
            with self.assertRaises(ValueError):
                enable(bad)
