# SPDX-License-Identifier: Apache-2.0
import contextlib
import importlib.util
import inspect
import unittest
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace

from stage_dp8_probe import CAPTURE


class Mask:
    ndim = 0

    def __init__(self, value):
        self.value = value

    def clone(self):
        return Mask(self.value)

    def copy_(self, other):
        self.value = other.value

    def zero_(self):
        self.value = False


class Runner:
    def capture_model(self, *, profile_only=False):
        self.seen = (self._hy4_native1536_graph_mask.value, profile_only)
        if self.fail:
            raise ArithmeticError
        return 47


class CaptureTest(unittest.TestCase):
    def test_restore_even_on_failure(self):
        for live in (False, True):
            for fail in (False, True):
                runner = Runner()
                runner.fail = fail
                mask = runner._hy4_native1536_graph_mask = Mask(live)
                scope = {
                    "torch": SimpleNamespace(inference_mode=contextlib.nullcontext),
                    "wraps": wraps,
                    "MethodType": MethodType,
                    "inspect": inspect,
                    "os": SimpleNamespace(getpid=lambda: 0),
                    "print": lambda *a, **k: None,
                }
                with TemporaryDirectory() as tmp:
                    module = Path(tmp) / "capture_probe.py"
                    module.write_text("def bind(runner, mask):\n" + CAPTURE)
                    spec = importlib.util.spec_from_file_location(
                        "capture_probe", module
                    )
                    test_module = importlib.util.module_from_spec(spec)
                    vars(test_module).update(scope)
                    spec.loader.exec_module(test_module)
                    test_module.bind(runner, mask)
                if fail:
                    with self.assertRaises(ArithmeticError):
                        runner.capture_model(profile_only=True)
                else:
                    self.assertEqual(runner.capture_model(), 47)
                self.assertEqual(runner.seen, (False, fail))
                self.assertIs(runner._hy4_native1536_graph_mask, mask)
                self.assertEqual(mask.value, live)
