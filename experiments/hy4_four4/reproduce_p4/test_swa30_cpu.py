# SPDX-License-Identifier: Apache-2.0
"""Check the SWA remap cache and its Core call site without importing vLLM."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = (Path(__file__).resolve().parent / "overlays/swa30/hcu_vllm_das"
          / "models/hy_v4_flash/swa_step_reuse.py")


def module(mode):
    spec = importlib.util.spec_from_file_location("swa_step_reuse", SOURCE)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, HCU_HY4_FLASH_STEP_WINDOW=mode):
        spec.loader.exec_module(result)
    return result


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.m = module("sample")
        self.state = self.m.Window()

    def test_publish_is_local(self):
        other = self.m.Window()
        owner = self.m.Window()
        meta = SimpleNamespace(fp8_extra_metadata=SimpleNamespace(_swa30=self.state))
        self.m.publish(meta, owner, 33)
        self.assertIs(self.state.producer[0](), owner)
        self.assertEqual(self.state.producer[1], 33)
        self.assertIsNone(other.producer)
        self.m.publish(SimpleNamespace(), owner, 55)
        self.assertEqual(self.state.producer[1], 33)

    def test_miss_and_hit(self):
        calls = []

        def compute():
            calls.append(True)
            return [3], [4]

        def get(k, check):
            return self.m.choose(self.state, k, compute, lambda a, b: a == b, check)

        result, hit = get(1, True)
        self.assertFalse(hit)
        for check in (True, False):
            reused, hit = get(1, check)
            self.assertTrue(hit)
            self.assertIs(reused, result)
        self.assertEqual(len(calls), 2)
        self.assertFalse(get(2, False)[1])
        self.assertEqual(len(calls), 3)

    def test_unequal_indices_or_lengths_fail(self):
        for candidate in (([1], [4]), ([3], [5]), ([3],)):
            self.state.key = 1
            self.state.value = ([3], [4])
            with self.assertRaises(RuntimeError):
                self.m.choose(self.state, 1, lambda: candidate, lambda a, b: a == b, True)

    def test_dispatch(self):
        name = "triton_convert_req_index_to_global_index"
        tree = ast.parse("def run(self,attn_metadata,uses_host_cache): return "
                         + name + "(1,2,3,value=5)")
        ns = {name: object()}
        layer = SimpleNamespace(num_heads=64)
        module("0").wire(tree.body[0], ns, layer)
        self.m.wire(tree.body[0], ns, SimpleNamespace(num_heads=32))
        self.assertNotIn("_hy4_reuse_remap", ns)
        self.m.wire(tree.body[0], ns, layer)
        self.assertIs(ns["_hy4_reuse_remap"], self.m.remap)
        ns["_hy4_reuse_remap"] = lambda *a, **kw: (a, kw)
        exec(compile(ast.fix_missing_locations(tree), "check", "exec"), ns)
        self.assertEqual(ns["run"](9, 10, False),
                         ((ns[name], 9, 10, False, 1, 2, 3), {"value": 5}))
        with self.assertRaises(RuntimeError):
            self.m.wire(tree.body[0], ns, layer)

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            module("invalid")


if __name__ == "__main__":
    unittest.main()
