"""CPU exception injection for the actual opt-in device-test cleanup bodies.

No Torch/native imports or GPU actions. Compile the unchanged checked-out test
functions and workspace-release functions, replacing only their GPU boundary.
"""
from __future__ import annotations

import ast
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import traceback
import unittest


ROOT = Path(__file__).resolve().parents[2]
DEVICE_TEST = ROOT / "tests/runtime_patch/test_qwen_pa_decode_device.py"
PA_SOURCE = ROOT / "vllm_hcu/ops/qwen_pa_decode.py"


def load_functions(path, names, namespace, *, omit_graph_initialization=False):
    definitions = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []  # Parametrization is supplied explicitly below.
            if omit_graph_initialization and node.name == "exercise":
                node.body = [statement for statement in node.body if not (
                    isinstance(statement, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "graph"
                            for target in statement.targets)
                    and isinstance(statement.value, ast.Constant)
                    and statement.value.value is None)]
            definitions.append(node)
    if {node.name for node in definitions} != set(names):
        raise AssertionError("Expected actual checked-out function definitions")
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)


class EarlyDeviceFailure(RuntimeError):
    pass


class DeviceTestCleanupTests(unittest.TestCase):
    def run_early_failure(self, *, tail=False, standalone=False, mutant=False):
        events = []
        device = "CPU-injected-device"
        existing = (device, "existing-stream")
        temporary = (device, "temporary-stream")
        storage = {existing: object()}
        failure = EarlyDeviceFailure("injected before CUDAGraph assignment")

        def inject(*args, **kwargs):
            storage[temporary] = object()
            events.append("original_failure")
            raise failure

        def synchronize(actual_device):
            self.assertEqual(actual_device, device)
            self.assertIn(temporary, storage)  # The real release has not deleted it.
            events.append("synchronize_before_release")

        def forbidden_graph(*args, **kwargs):
            self.fail("Early-failure fixture must not construct a Graph")

        torch = SimpleNamespace(
            inference_mode=nullcontext,
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: False,
                                 synchronize=synchronize, CUDAGraph=forbidden_graph))
        release_namespace = dict(torch=torch, _device_key=lambda d: d,
                                 _prepare_lock=threading.RLock(), _workspaces=storage)
        load_functions(PA_SOURCE, {"snapshot_prepared_streams", "release_profile_workspaces"},
                       release_namespace)
        pa = SimpleNamespace(
            snapshot_prepared_streams=release_namespace["snapshot_prepared_streams"],
            release_profile_workspaces=release_namespace["release_profile_workspaces"],
            _native_supported=inject, _standalone_route_supported=inject,
            _standalone_precision_qualified=lambda d: True, _oracle_calls=0,
            install_interface=lambda: None, install_standalone_route=lambda module: None)
        pages = SimpleNamespace(
            batch=1, initial=[512], rank=3 if standalone else 4,
            interleaved=standalone, pool=64, large=False, std=.0625,
            k=SimpleNamespace(stride=lambda: (32768, 16384, 256, 1)),
            out=SimpleNamespace(clone=object), q_storage=SimpleNamespace(zero_=inject),
            arguments=lambda scales: {}, native_args=lambda: (),
            failure_sample=lambda path: events.append("failure_sample_attempted"))
        namespace = dict(torch=torch, gc=gc, json=json, traceback=traceback,
                         Pages=lambda *args: pages, NEW_ENTRY="unchanged-entry",
                         LIBRARY_SHA="unchanged-library",
                         pytest=SimpleNamespace(fail=lambda message: self.fail(message)))
        load_functions(DEVICE_TEST,
                       {"exercise", "test_actual_DAS_new_entry_preserves_tail_at_both_interfaces"},
                       namespace, omit_graph_initialization=mutant)
        # These assignments affect isolated CPU namespaces, never installed modules.
        monkeypatch = SimpleNamespace(setenv=lambda *args: None, setattr=setattr)
        with tempfile.TemporaryDirectory() as directory:
            runtime = dict(pa=pa, device=device, output=Path(directory), launches=[],
                           native=SimpleNamespace(paged_attention=object()), raw=object(),
                           fa_utils=SimpleNamespace(_run_stride_aware_paged_attention=object()),
                           fallback=object())
            try:
                if tail:
                    namespace["test_actual_DAS_new_entry_preserves_tail_at_both_interfaces"](
                        runtime, monkeypatch, standalone)
                else:
                    namespace["exercise"](runtime, pages, "early", standalone)
            except BaseException as caught:
                error = caught
            else:
                self.fail("Injected original failure was lost")
            report_path = runtime["output"] / (
                "production_tail_route_large%d.json" % standalone if tail else "early.json")
            report = json.loads(report_path.read_text())
            self.assertFalse(report["qualified"])
            if mutant:
                self.assertIsInstance(error, UnboundLocalError)
                self.assertIs(error.__context__, failure)
                self.assertIn(temporary, storage)
                self.assertNotIn("synchronize_before_release", events)
            else:
                self.assertIs(error, failure)
                self.assertEqual(events.count("synchronize_before_release"), 1)
                self.assertLess(events.index("original_failure"),
                                events.index("synchronize_before_release"))
                self.assertEqual(set(storage), {existing})
                if not tail:
                    self.assertIn("EarlyDeviceFailure", report["failure"])
                    self.assertIn("failure_sample_attempted", events)

    def test_exercise_native_failure_before_graph_keeps_error_and_releases(self):
        self.run_early_failure()

    def test_exercise_standalone_failure_before_graph_keeps_error_and_releases(self):
        self.run_early_failure(standalone=True)

    def test_tail_native_failure_before_graph_keeps_error_and_releases(self):
        self.run_early_failure(tail=True)

    def test_tail_standalone_failure_before_graph_keeps_error_and_releases(self):
        self.run_early_failure(tail=True, standalone=True)

    def test_missing_initialization_control_reproduces_reviewed_failure(self):
        # Sensitivity control only; the checked-out device test is never edited.
        self.run_early_failure(mutant=True)


if __name__ == "__main__":
    unittest.main()
