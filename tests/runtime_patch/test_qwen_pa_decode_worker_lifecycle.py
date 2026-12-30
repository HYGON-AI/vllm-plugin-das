"""CPU-only lifecycle contracts: no Torch/native imports or device allocation.

Run with ``python -m unittest discover -s tests/runtime_patch
-p test_qwen_pa_decode_worker_lifecycle.py`` even without vLLM installed.
Actual FA, Core Graph and hardware qualification remain separate checks.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "vllm_hcu/v1/worker_framework_runtime.py"


class PALifecycleTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("pa_lifecycle_subject", RUNTIME)
        self.subject = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.subject)
        self.events = []
        self.stream = 7
        self.workspaces = set()
        self.pa = SimpleNamespace(
            enabled=lambda: True,
            configure_worker=lambda device, **kw: self.events.append(("configure", device, kw)),
            prepare_for_device=lambda device: True,
            graph_preparation_allowed=lambda device: self.pa.enabled(),
            workspace_size_bytes=lambda: 103_886_080,
            snapshot_prepared_streams=lambda device: frozenset(self.workspaces),
        )

        def prepare(device):
            self.events.append(("prepare", device, self.stream))
            self.workspaces.add(self.stream)
            return True

        def release(device, keep):
            self.events.append(("release_after_sync", device, keep))
            self.workspaces.intersection_update(keep)

        self.pa.prepare_for_stream = prepare
        self.pa.release_profile_workspaces = release

        @contextmanager
        def graph_capture(device):
            previous = self.stream
            self.stream = 23
            self.events.append(("core_context_enter", device, self.stream))
            try:
                yield "original_capture_context"
            finally:
                self.events.append(("core_context_exit", device, self.stream))
                self.stream = previous

        @contextmanager
        def device_context(device):
            self.events.append(("device", device))
            yield

        @contextmanager
        def stream_context(stream):
            previous = self.stream
            self.stream = stream
            try:
                yield
            finally:
                self.stream = previous

        self.graph_module = SimpleNamespace(graph_capture=graph_capture)
        self.envs = SimpleNamespace(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=False)
        self.modules = {
            "vllm_hcu.ops.qwen_pa_decode": self.pa,
            "vllm.v1.worker.gpu.cudagraph_utils": self.graph_module,
            "vllm.envs": self.envs,
            "vllm.logger": SimpleNamespace(init_logger=lambda name: SimpleNamespace(info=lambda *args: None)),
        }
        self.torch = SimpleNamespace(cuda=SimpleNamespace(device=device_context, stream=stream_context))
        self.import_patch = patch.object(self.subject.importlib, "import_module", side_effect=lambda name: self.modules[name])
        self.import_patch.start()
        self.addCleanup(self.import_patch.stop)
        self.torch_patch = patch.dict(sys.modules, {"torch": self.torch})
        self.torch_patch.start()
        self.addCleanup(self.torch_patch.stop)

    def worker(self, *, dbo=False, spec=None, v2=True, tp=1, pp=1, pcp=1, dcp=1, dp=1, mode="FULL", eager=False,
               kv_bytes=None, kv_dtype="fp8_e5m2", dtype="torch.bfloat16", head_size=256,
               q_heads=16, kv_heads=2):
        return SimpleNamespace(
            device="cuda:0", use_v2_model_runner=v2,
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(
                    enable_dbo=dbo, tensor_parallel_size=tp, pipeline_parallel_size=pp,
                    prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp,
                    data_parallel_size=dp,
                ),
                speculative_config=spec,
                model_config=SimpleNamespace(
                    enforce_eager=eager, dtype=dtype,
                    get_head_size=lambda: head_size,
                    get_num_attention_heads=lambda parallel: q_heads,
                    get_num_kv_heads=lambda parallel: kv_heads,
                ),
                cache_config=SimpleNamespace(kv_cache_memory_bytes=kv_bytes, cache_dtype=kv_dtype),
                compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name=mode)),
            ),
            model_runner=SimpleNamespace(device="cuda:0", main_stream=7),
        )

    def test_registration_is_device_bound_and_conservative(self):
        cases = [{}, {"dbo": True}, {"spec": object()}, {"v2": False}, {"tp": 2},
                 {"pp": 2}, {"pcp": 2}, {"dcp": 2}, {"dp": 2}]
        for index, case in enumerate(cases):
            self.events.clear()
            self.subject.configure_qwen_pa_decode_worker(self.worker(**case))
            self.assertEqual(self.events[0], ("configure", "cuda:0", {"allow_graphs": index == 0}))

    def test_disabled_registration_does_not_touch_core_capture(self):
        self.pa.enabled = lambda: False
        original = self.graph_module.graph_capture
        self.subject.configure_qwen_pa_decode_worker(self.worker())
        self.assertFalse(self.subject.install_qwen_pa_decode_graph_preparation())
        self.assertIs(self.graph_module.graph_capture, original)
        self.assertEqual(self.events, [])

    def test_ineligible_pa_keeps_budget_without_querying_head_metadata(self):
        for enabled, options in [(False, {}), (True, {"kv_dtype": "auto"}), (True, {"kv_bytes": 1024})]:
            with self.subTest(enabled=enabled, **options):
                self.pa.enabled = lambda value=enabled: value
                worker = self.worker(**options)
                with patch.object(worker.vllm_config.model_config, "get_head_size") as head_size:
                    self.subject.configure_qwen_pa_decode_worker(worker)
                    self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(worker, 123), 123)
                    head_size.assert_not_called()

    def test_manual_kv_budget_and_metadata_ineligible_models_never_prepare(self):
        cases = [
            {"kv_bytes": 1024**3}, {"kv_dtype": "auto"},
            {"kv_dtype": "fp8_e4m3"}, {"dtype": "torch.float16"},
            {"head_size": 128}, {"q_heads": 32}, {"kv_heads": 4},
        ]
        for case in cases:
            with self.subTest(case=case):
                self.events.clear()
                worker = self.worker(**case)
                self.subject.configure_qwen_pa_decode_worker(worker)
                self.assertEqual(self.events, [("configure", "cuda:0", {"allow_graphs": False})])
                worker.available_kv_cache_memory_bytes = 1024**3
                original_prepare = self.pa.prepare_for_device
                self.pa.prepare_for_device = lambda device: self.fail("Ineligible worker must not prepare/load PA")
                try:
                    result = self.subject.reserve_qwen_pa_decode_graph_memory(worker, 1024**3)
                finally:
                    self.pa.prepare_for_device = original_prepare
                self.assertEqual(result, 1024**3)
                self.assertEqual(worker.available_kv_cache_memory_bytes, 1024**3)
                self.assertFalse(self.workspaces)

    def test_manual_kv_budget_keeps_core_mm_ipc_adjustment(self):
        worker = self.worker(kv_bytes=1024**3)
        core_available = 1024**3 - 4096
        self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(worker, core_available), core_available)

    def test_unknown_model_metadata_is_conservative_fallback(self):
        for field in ("model_head_metadata", "cache_manual_budget_schema"):
            with self.subTest(missing=field):
                self.events.clear()
                worker = self.worker()
                if field == "model_head_metadata":
                    del worker.vllm_config.model_config.get_num_kv_heads
                else:
                    del worker.vllm_config.cache_config.kv_cache_memory_bytes
                self.subject.configure_qwen_pa_decode_worker(worker)
                self.assertEqual(self.events, [("configure", "cuda:0", {"allow_graphs": False})])
                self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(worker, 1024**3), 1024**3)

    def test_context_hook_uses_actual_core_stream_before_capture_and_restores(self):
        self.assertTrue(self.subject.install_qwen_pa_decode_graph_preparation())
        self.assertFalse(self.subject.install_qwen_pa_decode_graph_preparation())
        with self.graph_module.graph_capture("cuda:0") as context:
            self.assertEqual(context, "original_capture_context")
            self.events.append(("actual_capture_would_start",))
        self.assertEqual(self.events, [
            ("core_context_enter", "cuda:0", 23), ("prepare", "cuda:0", 23),
            ("actual_capture_would_start",), ("core_context_exit", "cuda:0", 23),
        ])
        self.assertEqual(self.stream, 7)

    def test_denied_device_context_is_unchanged_and_does_not_prepare(self):
        self.subject.install_qwen_pa_decode_graph_preparation()
        self.pa.graph_preparation_allowed = lambda device: False
        with self.graph_module.graph_capture("cuda:0"):
            pass
        self.assertFalse(self.workspaces)

    def test_main_stream_workspace_prepares_without_entering_a_graph(self):
        runner = self.worker().model_runner
        self.stream = 41
        self.assertTrue(self.subject.prepare_qwen_pa_decode_profile(runner))
        self.assertEqual(self.workspaces, {7})
        self.assertEqual(self.stream, 41)

    def test_unavailable_extension_does_not_allocate_profile_workspace(self):
        self.pa.prepare_for_device = lambda device: False
        self.assertFalse(self.subject.prepare_qwen_pa_decode_profile(self.worker().model_runner))
        self.assertEqual(self.events, [])

    def test_profile_cleanup_follows_core_teardown_preserves_main_and_does_not_leak(self):
        runner = self.worker().model_runner
        self.workspaces.add(7)
        for stream in (23, 29):
            def profile():
                self.workspaces.add(stream)
                self.events.append(("core_graphs_destroyed",))
                return 400_000_000
            result = self.subject.profile_qwen_pa_decode_graph_memory(runner, profile)
            self.assertEqual(result, 400_000_000)
            self.assertEqual(runner._hcu_pa_profile_workspace_bytes, 103_886_080)
            self.assertEqual(self.workspaces, {7})
            self.assertEqual(self.events[-2][0], "core_graphs_destroyed")
            self.assertEqual(self.events[-1][0], "release_after_sync")

    def test_failed_core_teardown_keeps_buffers_alive(self):
        runner = self.worker().model_runner
        def profile():
            self.workspaces.add(23)
            raise RuntimeError("Core teardown failed")
        with self.assertRaisesRegex(RuntimeError, "Core teardown"):
            self.subject.profile_qwen_pa_decode_graph_memory(runner, profile)
        self.assertEqual(self.workspaces, {23})
        self.assertEqual(runner._hcu_pa_profile_workspace_bytes, 0)
        self.assertFalse(any(event[0] == "release_after_sync" for event in self.events))

    def test_budget_accounts_for_real_measurement_not_flag_alone(self):
        size = self.pa.workspace_size_bytes()
        cases = [
            (False, size, size, size),
            (True, size, size, 0),
            (True, 0, size, size),
            (True, size, 0, size),
            (True, size, size // 2, size // 2),
        ]
        for flag, estimate, observed, expected_reserve in cases:
            worker = self.worker()
            worker.cudagraph_memory_estimate = estimate
            worker.model_runner._hcu_pa_profile_workspace_bytes = observed
            worker.available_kv_cache_memory_bytes = 10 * size
            self.envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = flag
            result = self.subject.reserve_qwen_pa_decode_graph_memory(worker, 10 * size)
            self.assertEqual(result, 10 * size - expected_reserve)
            self.assertEqual(worker.available_kv_cache_memory_bytes, result)

    def test_graph_none_eager_denied_and_unavailable_do_not_reserve(self):
        for worker in (self.worker(mode="NONE"), self.worker(eager=True)):
            self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(worker, 123), 123)
        self.pa.graph_preparation_allowed = lambda device: False
        self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(self.worker(), 123), 123)
        self.pa.graph_preparation_allowed = lambda device: True
        self.pa.prepare_for_device = lambda device: False
        self.assertEqual(self.subject.reserve_qwen_pa_decode_graph_memory(self.worker(), 123), 123)

    def test_budget_exhaustion_is_not_silently_clamped(self):
        with self.assertRaisesRegex(RuntimeError, "no KV cache budget"):
            self.subject.reserve_qwen_pa_decode_graph_memory(self.worker(), 123)

    def test_profile_measurement_credit_is_bounded_by_returned_estimate(self):
        runner = self.worker().model_runner
        def profile():
            self.workspaces.add(23)
            return 5
        self.subject.profile_qwen_pa_decode_graph_memory(runner, profile)
        self.assertEqual(runner._hcu_pa_profile_workspace_bytes, 5)

    def test_worker_and_runner_calls_are_in_real_lifecycle_methods(self):
        worker = ast.parse((ROOT / "vllm_hcu/v1/worker.py").read_text())
        runner = ast.parse((ROOT / "vllm_hcu/v1/hcu_model_runner_v2.py").read_text())
        def method(tree, name):
            return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        init = method(worker, "init_device")
        calls = {ast.unparse(node.func): node.lineno for node in ast.walk(init) if isinstance(node, ast.Call)}
        self.assertLess(calls["torch.accelerator.set_device_index"], calls["configure_qwen_pa_decode_worker"])
        self.assertLess(calls["configure_qwen_pa_decode_worker"], calls["MemorySnapshot"])
        profile = method(runner, "profile_run")
        prep = next(node for node in ast.walk(profile) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "prepare_qwen_pa_decode_profile")
        parent_profiles = [node for node in ast.walk(profile) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "profile_run"]
        self.assertTrue(all(prep.lineno < node.lineno for node in parent_profiles))
        self.assertIn("profile_qwen_pa_decode_graph_memory", ast.unparse(method(runner, "profile_cudagraph_memory")))
        self.assertIn("reserve_qwen_pa_decode_graph_memory", ast.unparse(method(worker, "determine_available_memory")))


if __name__ == "__main__":
    unittest.main()
