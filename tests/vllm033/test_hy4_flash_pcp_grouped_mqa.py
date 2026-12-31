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

        def jit(fn=None, **kwargs):
            return fn if fn is not None else lambda kernel: kernel

        mods = {
            "vllm": NS(envs=NS(VLLM_BATCH_INVARIANT=False)),
            "vllm.config": NS(CUDAGraphMode=self.modes),
            "vllm.triton_utils": NS(tl=NS(constexpr=int), triton=NS(jit=jit)),
            "torch": self.torch,
            "_hy4_test.environment": NS(fp8_fusions_enabled=lambda: True),
        }
        update = patch.dict(sys.modules, mods)
        update.start()
        self.addCleanup(update.stop)
        spec = importlib.util.spec_from_file_location("_hy4_test.models.flash.g4", path)
        self.g4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.g4)
        dev = NS(type="cuda")
        self.cache = NS(device=dev, dtype="uint8", ndim=3, shape=(4000, 64, 132),
                        stride=self.stride(2015232), storage_offset=lambda: 16)
        self.km = NS(block_table=NS(device=dev, dtype="int32", ndim=2, shape=(2, 1024)),
                     num_actual_tokens=1024, pcp=object(), write_metadata=object())
        self.q = NS(device=dev, dtype="fp8", shape=(16384, 128), is_contiguous=lambda: True)

    @staticmethod
    def stride(pitch):
        values = (pitch, 132, 1)
        return lambda axis=None: values if axis is None else values[axis]

    def test_automatic_without_launch_flags(self):
        with patch.dict(os.environ, {}, clear=True):
            # The scorer never consumes a parallel or transfer configuration.
            self.assertTrue(self.g4.enabled(16))
            os.environ[self.g4.FLAG] = "0"
            self.assertFalse(self.g4.enabled(16))
            os.environ[self.g4.FLAG] = "yes"
            with self.assertRaises(ValueError):
                self.g4.enabled(16)

    def test_format_and_runtime(self):
        with patch.dict(os.environ, {}, clear=True):
            self.props.multi_processor_count = 64
            self.assertTrue(self.g4.enabled(16))
            for obj, field, bad in [
                (self.props, "gcnArchName", "gfx938"),
                (self.g4.envs, "VLLM_BATCH_INVARIANT", True),
                (sys.modules["_hy4_test.environment"], "fp8_fusions_enabled", lambda: False),
            ]:
                with self.subTest(field=field), patch.object(obj, field, bad):
                    self.assertFalse(self.g4.enabled(16))
            self.assertFalse(self.g4.enabled(32))

    def admit(self, mode=1, width=64000, budget=65536000):
        return self.g4.admit(mode, self.km, self.q, self.cache, width, budget)

    def test_v2_full_capture_uses_none_mode(self):
        self.assertFalse(self.g4.full_graph(self.modes.NONE))
        self.assertTrue(self.g4.full_graph(self.modes.FULL))
        with patch.object(self.cuda, "is_current_stream_capturing", lambda: True):
            self.assertTrue(self.g4.full_graph(self.modes.NONE))
            self.assertFalse(self.g4.full_graph(self.modes.PIECEWISE))
            self.assertTrue(self.admit(mode=self.modes.NONE))
            self.assertFalse(self.admit(mode=self.modes.PIECEWISE))
            self.assertFalse(self.admit(mode=self.modes.NONE, width=64001))

    def test_layout_and_capture(self):
        self.assertTrue(self.admit())
        self.assertTrue(self.admit(mode=0, width=15360))
        self.assertTrue(self.admit(mode=2))
        with patch.object(self.cuda, "is_current_stream_capturing", lambda: True):
            self.assertTrue(self.admit(mode=2))
            self.assertFalse(self.admit(mode=1))
        self.assertFalse(self.admit(width=64001))
        self.assertFalse(self.admit(width=0))
        self.assertFalse(self.admit(budget=3 * 64000))
        self.assertTrue(self.admit(budget=65535999))
        self.km.pcp = self.km.write_metadata = None
        for pitch in (8448, 16384, 1385472, 2015232):
            self.cache.stride = self.stride(pitch)
            self.assertTrue(self.admit(width=4096))
            self.assertTrue(self.admit(width=65536))
        for obj, name, value in [
            (self.km.block_table, "shape", (2, 999)),
            (self.km.block_table, "shape", (0, 1024)),
            (self.km.block_table, "shape", (1024, 1024)),
            (self.q, "dtype", "bf16"),
            (self.q, "is_contiguous", lambda: False),
            (self.cache, "stride", self.stride(8449)),
            (self.cache, "stride", self.stride(8192)),
            (self.cache, "stride", lambda: (8448, 1, 132)),
            (self.cache, "storage_offset", lambda: 8),
            (self.cuda, "is_current_stream_capturing", lambda: True),
        ]:
            with self.subTest(field=name), patch.object(obj, name, value):
                self.assertFalse(self.admit())

    def test_graph_tiles(self):
        for rows, requests, group in [(48, 6, 8), (256, 32, 8), (32, 2, 8),
                                      (12, 2, 4), (24, 4, 4), (40, 4, 4)]:
            self.assertEqual(self.g4.graph_group(rows, requests), group)

    def test_expand_admission(self):
        table = NS(ndim=2, shape=(4, 1024), stride=lambda axis: 1)
        self.assertTrue(self.g4.admit_expansion(1024, table, 64000))
        self.assertTrue(self.g4.admit_expansion(64, table, 4096))
        self.assertTrue(self.g4.admit_expansion(1024, table, 65536))
        self.assertFalse(self.g4.admit_expansion(0, table, 4096))
        self.assertFalse(self.g4.admit_expansion(1028, table, 4096))
        self.assertEqual(self.g4.query_chunk(65536, 8192 * 65536), 1024)
        self.assertFalse(self.g4.admit_expansion(127, table, 64000))
        self.assertFalse(self.g4.admit_expansion(128, table, 63999))
        for shape in ((0, 1024), (4, 999), (5, 1024)):
            table.shape = shape
            self.assertFalse(self.g4.admit_expansion(1024, table, 64000))
        table.shape = (8, 512)
        self.assertTrue(self.g4.admit_expansion(1024, table, 32768))
        table.shape = (8, 513)
        self.assertFalse(self.g4.admit_expansion(1024, table, 32832))
        table.shape = (5, 1024)
        self.assertFalse(self.g4.admit_expansion(1024, table, 64000))
        self.assertTrue(self.g4.admit_expansion(1024, table, 15360))
        table.stride = lambda axis: 2
        self.assertFalse(self.g4.admit_expansion(1024, table, 15360))

    def test_local_query_count(self):
        self.cache.stride = self.stride(1385472)
        for n, expected in [(0, False), (8, True), (124, True), (127, False),
                            (128, True), (129, False), (512, True), (1024, True),
                            (1028, True), (2048, True), (4096, True), (8192, True)]:
            self.km.num_actual_tokens = n
            self.q.shape = (n * 16, 128)
            self.assertEqual(self.admit(width=15360), expected)

    def test_chunk_respects_score_budget_and_g4_rows(self):
        width = 15360
        for n in (128, 1024, 2048, 4096, 8192):
            for rows in (4, 5, 511, 1001, 1024, 4096, 8192):
                budget = rows * width
                chunk = self.g4.query_chunk(width, budget)
                self.assertGreaterEqual(chunk, 4)
                self.assertEqual(chunk % 4, 0)
                self.assertLessEqual(chunk * width, budget)
                parts = [min(chunk, n - i) for i in range(0, n, chunk)]
                self.assertEqual(sum(parts), n)
                self.assertTrue(all(size % 4 == 0 for size in parts))


@unittest.skipUnless(os.environ.get("HCU_TEST_PCP_MQA_G4") == "1", "opt-in HCU test")
class TestGroupedScores(unittest.TestCase):
    def test_graph_replay_uses_current_owners_pages_and_lengths(self):
        import torch
        from hcu_vllm_das.models.hy_v4_flash.pcp_grouped_mqa import grouped_logits

        if (not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936"):
            self.skipTest("requires gfx936")
        with torch.inference_mode():
            dtype = torch.float8_e4m3fn
            gen = torch.Generator().manual_seed(273)
            raw = torch.empty_strided(
                (12, 8448), (16384, 1), dtype=torch.uint8, device="cuda",
            )
            raw[:, :8192].copy_(torch.randn(12, 8192, generator=gen).to(dtype).view(torch.uint8))
            raw[:, 8192:].view(torch.float32).fill_(0.125)
            cache = raw.as_strided((12, 64, 132), (16384, 132, 1))
            q = torch.randn(16, 1, 16, 128, generator=gen).to(dtype).cuda()
            weights = torch.randn(16, 16, generator=gen).cuda()
            upper = torch.full((16,), 128, dtype=torch.int32, device="cuda")
            owner = torch.arange(16, device="cuda") // 8
            table = torch.arange(8, device="cuda", dtype=torch.int32).view(4, 2)

            def score(group):
                return grouped_logits(q, cache, weights, upper, owner, table[owner],
                                      128, graph_tile=group)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for tile in (4, 8):
                    score(tile)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        actual = score(tile)
                    for run in (8, 3, 1, 6):
                        owner.copy_((torch.arange(16, device="cuda") // run) % 4)
                        table.copy_((table + 1) % 12)
                        upper.copy_(torch.tensor(
                            [0, 1, 63, 64, 65, 66, 127, 128] * 2, device="cuda",
                        ))
                        graph.replay()
                        expected = score(None)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.cuda.current_stream().wait_stream(stream)

    def test_expanded_matches_live_pages(self):
        import torch
        from hcu_vllm_das.models.hy_v4_flash.pcp_grouped_mqa import grouped_logits
        from hcu_vllm_das.models.hy_v4_flash.pcp_mqa_expand import expanded_logits

        if (not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936"):
            self.skipTest("requires gfx936")
        with torch.inference_mode():
            n, width, pitch = 128, 12288, 2015232
            cache = torch.empty_strided(
                (6, 64, 132), (pitch, 132, 1), device="cuda", dtype=torch.uint8,
            )
            raw = cache.as_strided((6, 8448), (pitch, 1))
            # Include FP8 subnormals, negative zero and the largest finite codes.
            x = torch.arange(256, device="cuda", dtype=torch.int32)
            x[(x & 127) == 127] = 126
            raw[:, :8192].copy_(x.byte().repeat(32)[None, :])
            raw[:, 8192:].view(torch.float32).fill_(0.25)
            q = x.byte().repeat(n * 8).view(n, 1, 16, 128).view(torch.float8_e4m3fn)
            weights = torch.linspace(-1., 1., n * 16, device="cuda").view(n, 16)
            upper = torch.tensor([0, 1, 63, 65, 127, 64, 32, 128],
                                 device="cuda", dtype=torch.int32).repeat(n // 8)
            owners = (torch.arange(n, device="cuda") // 9) % 2
            table = torch.full((3, 1024), -1, device="cuda", dtype=torch.int32)
            table[:2, :2] = torch.tensor([[1, 5], [1, 4]], device="cuda")
            reference = grouped_logits(q, cache, weights, upper, owners, table[owners], width)
            packed = expanded_logits(q, cache, weights, upper, owners, table, width)
            self.assertTrue(torch.equal(reference.view(torch.int32), packed.view(torch.int32)))

    def test_expanded_groups_match_independent_pages(self):
        import torch
        from hcu_vllm_das.models.hy_v4_flash.pcp_grouped_mqa import grouped_logits
        from hcu_vllm_das.models.hy_v4_flash.pcp_mqa_expand import expanded_logits

        if (not torch.cuda.is_available()
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx936"):
            self.skipTest("requires gfx936")

        # Two query groups and a four-row tail. Exercise a shared page, a
        # request boundary within a group, partially visible pages and padding.
        rng = torch.Generator().manual_seed(731)
        dtype = torch.float8_e4m3fn
        keys = torch.randn(16, 8192, generator=rng).to(dtype)
        cache = torch.empty_strided(
            (16, 64, 132), (16384, 132, 1), device="cuda", dtype=torch.uint8,
        )
        flat = cache.as_strided((16, 8448), (cache.stride(0), 1))
        flat[:, :8192].copy_(keys.view(torch.uint8))
        flat[:, 8192:].view(torch.float32).copy_(torch.rand(16, 64, generator=rng))
        q = torch.randn(20, 1, 16, 128, generator=rng).to(dtype).cuda()
        weights = torch.randn(20, 16, generator=rng).cuda()
        table = torch.tensor([[4, 2, 14], [4, 1, 7], [9, -1, -1]],
                             dtype=torch.int32, device="cuda")
        lengths = torch.tensor(
            [0, 1, 63, 64, 65, 127, 128, 191, 64, 192, 66, 2, 99, 0, 64, 1, 64, 4, 32, 1],
            dtype=torch.int32, device="cuda",
        )
        owners = torch.tensor([0] * 11 + [1] * 3 + [2] * 6, device="cuda")
        for n in (4, 8, 12, 16, 20):
            with self.subTest(rows=n):
                args = q[:n], cache, weights[:n], lengths[:n], owners[:n]
                expected = grouped_logits(*args, table[owners[:n]], 192)
                actual = expanded_logits(*args, table, 192)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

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
