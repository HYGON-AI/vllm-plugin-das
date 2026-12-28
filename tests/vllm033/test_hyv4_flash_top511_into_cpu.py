# SPDX-License-Identifier: Apache-2.0
"""CPU destination/dispatch contracts; native GPU numerics are not claimed."""
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, MODEL / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan = load("flash_into_plan_cpu", "indexpool_prefix_plan.py")
into = load("flash_into_cpu", "indexpool_select_into.py")


class FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class Kernel:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return self.fn


def fingerprint_fixture(value):
    return value


class SelectIntoCPU(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_default_off_does_not_resolve_core(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(into.resolve_select_into())

    def test_body_binding_rejects_changed_core(self):
        provider = SimpleNamespace(select_indexpool_groups=fingerprint_fixture)
        baseline = into._body_digest(fingerprint_fixture)
        with patch.object(into, "_BODIES", {"select_indexpool_groups": baseline}):
            self.assertTrue(into._core_matches(provider))
        with patch.object(into, "_BODIES", {"select_indexpool_groups": "changed"}):
            self.assertFalse(into._core_matches(provider))
        self.assertFalse(into._core_matches(SimpleNamespace()))

    def _score_plan(self, callback):
        rows, width = 5, 64
        upper = torch.tensor([0, 1, 16, 63, 64], dtype=torch.int32)
        cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
        q = torch.arange(rows, dtype=torch.float32)[:, None]
        weights = torch.ones(rows, 16)
        expected = torch.arange(rows, dtype=torch.int32)[:, None].expand(-1, 511).clone()
        selected = []

        def score(query, *args, **kwargs):
            # Encode query-row identity to catch chunk placement mistakes.
            return query[0].expand(-1, width).clone()

        def select(logits, bounds, budget):
            selected.append(len(bounds))
            return logits[:, :1].to(torch.int32).expand(-1, budget)

        pages = [(torch.tensor([1]), ((0, rows, torch.tensor([0])),))]
        actual, calls = plan.score_plan((lambda *a: None, score), q, cache, weights,
                                       upper, width, 2, select, pages,
                                       select_into=callback)
        self.assertEqual(calls, 3)
        self.assertTrue(torch.equal(actual, expected))
        return selected

    def test_old_selector_and_ineligible_fallback_preserve_chunks(self):
        self.assertEqual(self._score_plan(None), [2, 2, 1])
        self.assertEqual(self._score_plan(lambda *args: False), [2, 2, 1])

    def test_into_destination_is_final_group_storage(self):
        storage = []

        def select_into(logits, bounds, budget, destination):
            storage.append((destination.untyped_storage().data_ptr(), destination.storage_offset()))
            destination.copy_(logits[:, :1].to(torch.int32).expand(-1, budget))
            return True

        self.assertEqual(self._score_plan(select_into), [])
        self.assertEqual(len({ptr for ptr, _ in storage}), 1)
        self.assertEqual([offset for _, offset in storage], [0, 2 * 511, 4 * 511])

    def _runtime(self, fail_native=False):
        calls = []
        environment = ModuleType("hcu_vllm_das.environment")
        environment.fp8_fusions_enabled = lambda: True
        switch = ModuleType("hcu_adapter.infra.kill_switch")
        switch.op_disabled = lambda name: False

        def mapping(logits, lengths, scores, offsets, *args, **kwargs):
            calls.append(("mapping", logits, lengths, scores))
            offsets.zero_()

        def native(scores, lengths, **kwargs):
            calls.append(("native", scores, lengths))
            if fail_native:
                raise RuntimeError("native failure")

        def post(logits, indices, lengths, destination, *args, **kwargs):
            calls.append(("post", logits, destination))
            destination.fill_(7)

        provider = SimpleNamespace(
            triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
            _indexpool_supported_device=lambda _: True,
            _topk_live_scores=Kernel(mapping),
            _indexpool_top511_output=Kernel(post),
        )
        modules = {"hcu_vllm_das.environment": environment,
                   "hcu_adapter.infra.kill_switch": switch}
        return provider, native, modules, calls

    def test_reuses_core_kernels_original_logits_and_preallocated_output(self):
        provider, native, modules, calls = self._runtime()
        # Nonzero storage offset, padded row stride and ragged/empty prefixes.
        logits = torch.full((4, 80), float("nan"))[1:3, :64].as_subclass(FakeCudaTensor)
        upper = torch.tensor([0, 37], dtype=torch.int32)
        out = torch.full((4, 511), -99, dtype=torch.int32)[1:3]
        allocations = []
        original_empty = torch.empty

        def empty(shape, **kwargs):
            allocations.append(shape)
            return original_empty(shape, **kwargs)

        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "CPU-contract"), \
                patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=64)), \
                patch.object(torch, "empty", side_effect=empty):
            self.assertTrue(into._select_into(provider, native, logits, upper, 511, out))
        self.assertEqual([c[0] for c in calls], ["mapping", "native", "post"])
        self.assertIs(calls[0][1], logits)
        self.assertIs(calls[2][1], logits)
        self.assertIs(calls[2][2], out)
        self.assertTrue(torch.equal(calls[0][2], upper))
        self.assertEqual(allocations, [(2, 512), (2, 512)])  # FP32 scores and Top512 IDs only
        self.assertTrue(torch.equal(out, torch.full_like(out, 7)))
        self.assertTrue(torch.isnan(logits).all())  # The helper never mutates source scores.

    def test_destination_rejection_precedes_any_kernel(self):
        provider, native, modules, calls = self._runtime()
        logits = torch.ones(2, 1024).as_subclass(FakeCudaTensor)
        upper = torch.tensor([0, 100], dtype=torch.int32)
        wrong = torch.empty(2, 511, dtype=torch.int64)
        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "CPU-contract"):
            self.assertFalse(into._select_into(provider, native, logits, upper, 511, wrong))
        self.assertEqual(calls, [])

    def test_alias_destination_rejected_before_any_kernel(self):
        provider, native, modules, calls = self._runtime()
        logits = torch.ones(2, 1024).as_subclass(FakeCudaTensor)
        upper = torch.tensor([0, 100], dtype=torch.int32)
        alias = logits.as_subclass(torch.Tensor).view(torch.int32).reshape(-1)[:1022].reshape(2, 511)
        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "CPU-contract"):
            self.assertFalse(into._select_into(provider, native, logits, upper, 511, alias))
        self.assertEqual(calls, [])

    def test_master_and_kill_switch_reject_without_launches(self):
        for master_off in (False, True):
            provider, native, modules, calls = self._runtime()
            if master_off:
                modules["hcu_vllm_das.environment"].fp8_fusions_enabled = lambda: False
            else:
                modules["hcu_adapter.infra.kill_switch"].op_disabled = lambda _: True
            with patch.dict(sys.modules, modules):
                self.assertFalse(into._select_into(provider, native, None, None, 511, None))
            self.assertEqual(calls, [])

    def test_native_failure_propagates_without_post_or_fallback(self):
        provider, native, modules, calls = self._runtime(fail_native=True)
        logits = torch.ones(2, 1024).as_subclass(FakeCudaTensor)
        upper = torch.tensor([0, 100], dtype=torch.int32)
        out = torch.full((2, 511), -9, dtype=torch.int32)
        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "CPU-contract"), \
                patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=64)):
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                into._select_into(provider, native, logits, upper, 511, out)
        self.assertEqual([c[0] for c in calls], ["mapping", "native"])
        self.assertTrue(torch.equal(out, torch.full_like(out, -9)))


if __name__ == "__main__":
    unittest.main()
