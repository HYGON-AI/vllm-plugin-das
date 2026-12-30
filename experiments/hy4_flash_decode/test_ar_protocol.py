# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bench_ar import dispatch_info


class ProtocolTest(unittest.TestCase):
    @patch.dict(
        os.environ, {"AITER_AR_MAX_SIZE_MB": "8", "AITER_AR_SMALL_MESSAGE": "ll128"}
    )
    def test_threshold(self):
        ar = SimpleNamespace(
            max_size=128 << 20,
            _all_reduce_max_size=8 << 20,
            small_ar_mode="ll128",
            transport="ipc",
        )
        self.assertEqual(
            dispatch_info(ar),
            {"mode": "ll128", "max_bytes": 8388608, "transport": "ipc"},
        )
        ar.max_size = 8 << 20
        with self.assertRaises(ValueError):
            dispatch_info(ar)
        ar.max_size = 128 << 20
        ar.small_ar_mode = "off"
        with self.assertRaises(ValueError):
            dispatch_info(ar)
