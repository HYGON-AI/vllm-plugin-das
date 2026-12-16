# SPDX-License-Identifier: Apache-2.0
"""CPU-only guard tests and opt-in numerical checks for the PCP scorer."""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


class TestAdmission(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parents[2] / (
            "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_grouped_mqa.py"
        )
        self.props = NS(gcnArchName="gfx936:xnack-", multi_processor_count=80)
        self.cuda = NS(
            is_available=lambda: True, current_device=lambda: 0,
            get_device_properties=lambda _: self.props,
            is_current_stream_capturing=lambda: False,
        )
        self.torch = NS(cuda=self.cuda, uint8="uint8", int32="int32", float8_e4m3fn="fp8")
        self.modes = NS(NONE=0, PIECEWISE=1, FULL=2)
        mods = {
            "vllm": NS(envs=NS(VLLM_BATCH_INVARIANT=False)),
            "vllm.config": NS(CUDAGraphMode=self.modes),
            "vllm.triton_utils": NS(tl=NS(), triton=NS(jit=lambda fn: fn)),
            "torch": self.torch,
            "_hy4_test.environment": NS(custom_ops_enabled=lambda: True),
        }
        update = patch.dict(sys.modules, mods)
        update.start()
        self.addCleanup(update.stop)
        spec = importlib.util.spec_from_file_location("_hy4_test.models.flash.g4", path)
        self.g4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.g4)
        self.config = NS(
            parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=8,
                               data_parallel_size=1, pipeline_parallel_size=1,
                               decode_context_parallel_size=1, enable_expert_parallel=True),
            kv_transfer_config=NS(kv_role="kv_producer"),
            cache_config=NS(cache_dtype="fp8_ds_mla"),
            attention_config=NS(hisparse_config=None),
        )
        dev = NS(type="cuda")
        self.cache = NS(device=dev, dtype="uint8", ndim=3, shape=(4000, 64, 132),
                        stride=lambda: (2015232, 132, 1), storage_offset=lambda: 16)
        self.km = NS(block_table=NS(device=dev, dtype="int32", ndim=2, shape=(2, 1024)),
                     num_actual_tokens=1024, pcp=object(), write_metadata=object())
        self.q = NS(device=dev, dtype="fp8", shape=(16384, 128), is_contiguous=lambda: True)

    def test_default_off(self):
        with patch.dict(os.environ):
            os.environ.pop(self.g4.FLAG, None)
            self.assertFalse(self.g4.enabled(self.config, 16, 4, 511))
            os.environ[self.g4.FLAG] = "yes"
            with self.assertRaises(ValueError):
                self.g4.enabled(self.config, 16, 4, 511)

    def test_topology_and_hardware(self):
        with patch.dict(os.environ, {self.g4.FLAG: "1"}):
            self.assertTrue(self.g4.enabled(self.config, 16, 4, 511))
            for obj, field, bad in [
                (self.props, "multi_processor_count", 64),
                (self.props, "gcnArchName", "gfx938"),
                (self.config.parallel_config, "enable_expert_parallel", False),
                (self.config.parallel_config, "prefill_context_parallel_size", 1),
                (self.config.kv_transfer_config, "kv_role", "kv_consumer"),
                (self.config.attention_config, "hisparse_config", object()),
                (self.config.cache_config, "cache_dtype", "auto"),
                (self.g4.envs, "VLLM_BATCH_INVARIANT", True),
            ]:
                with self.subTest(field=field), patch.object(obj, field, bad):
                    self.assertFalse(self.g4.enabled(self.config, 16, 4, 511))
            self.assertFalse(self.g4.enabled(self.config, 32, 4, 511))

    def admit(self, mode=1, width=64000, budget=65536000):
        return self.g4.admit(mode, self.km, self.q, self.cache, width, budget)

    def test_layout_and_capture(self):
        self.assertTrue(self.admit())
        self.assertTrue(self.admit(mode=0, width=15360))
        self.assertFalse(self.admit(mode=2))
        self.assertFalse(self.admit(width=64001))
        self.assertFalse(self.admit(budget=65535999))
        for obj, name, value in [
            (self.km, "pcp", None),
            (self.km, "write_metadata", None),
            (self.km.block_table, "shape", (2, 999)),
            (self.km.block_table, "shape", (33, 1024)),
            (self.q, "dtype", "bf16"),
            (self.q, "is_contiguous", lambda: False),
            (self.cache, "stride", lambda: (8448, 132, 1)),
            (self.cache, "storage_offset", lambda: 8),
            (self.cuda, "is_current_stream_capturing", lambda: True),
        ]:
            with self.subTest(field=name), patch.object(obj, name, value):
                self.assertFalse(self.admit())

    def test_local_query_count(self):
        self.cache.stride = lambda: (1385472, 132, 1)
        for n, expected in [(0, False), (127, False), (128, True), (129, False),
                            (512, True), (1024, True), (1028, False)]:
            self.km.num_actual_tokens = n
            self.q.shape = (n * 16, 128)
            self.assertEqual(self.admit(width=15360), expected)


@unittest.skipUnless(os.environ.get("HCU_TEST_PCP_MQA_G4") == "1", "opt-in HCU test")
class TestGroupedScores(unittest.TestCase):
    def test_owner_page_and_partial_rows(self):
        import torch
        from hcu_vllm_das.models.hy_v4_flash.pcp_grouped_mqa import grouped_logits

        if (not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936"):
            self.skipTest("requires gfx936")
        with torch.inference_mode():
            n, width, pitch = 128, 12288, 1385472
            cache = torch.empty_strided(
                (6, 64, 132), (pitch, 132, 1), device="cuda", dtype=torch.uint8,
            )
            raw = cache.as_strided((6, 8448), (pitch, 1))
            # Small exactly representable integers make the oracle deterministic.
            keys = torch.arange(1, 7, dtype=torch.float32, device="cuda")[:, None, None]
            keys = keys.expand(6, 64, 128).to(torch.float8_e4m3fn).contiguous()
            raw[:, :8192].copy_(keys.reshape(6, 8192).view(torch.uint8))
            raw[:, 8192:].view(torch.float32).fill_(0.5)
            q = torch.ones((n, 1, 16, 128), device="cuda").to(torch.float8_e4m3fn)
            w = torch.ones((n, 16), device="cuda")
            lengths = torch.tensor([0, 1, 63, 65, 127, 64, 32, 128],
                                   device="cuda", dtype=torch.int32).repeat(n // 8)
            owners = (torch.arange(n, device="cuda") // 9) % 2
            table = torch.full((n, width // 64), -1, device="cuda", dtype=torch.int32)
            table[:, 0] = 4 - owners
            table[:, 1] = owners
            table[7, 0] = 5  # same owner as rows 4..6, different physical page
            table[lengths == 0] = -1
            out = grouped_logits(q, cache, w, lengths, owners, table, width)
            positions = torch.arange(width, device="cuda")
            expected = (table[:, positions // 64].float() + 1) * (128 * 16 * 0.5)
            expected.masked_fill_(positions[None] >= lengths[:, None], 0.)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
