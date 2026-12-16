# SPDX-License-Identifier: Apache-2.0
"""CPU checks for target-only Flash placement and pre-dispatch counters.

Run with python3 -B tests/vllm033/test_hyv4_flash_static_routing.py.
For the optional real Core dispatch check, point HYV4_CORE033_ROOT at the
directory containing vllm/. No Core import or accelerator is required.
"""

import ast
import importlib
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]
FLASH = ROOT / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"
CORE = Path(os.getenv("HYV4_CORE033_ROOT") or os.getenv("VLLM_TARGET_ROOT")
            or ROOT.parent / "core") / "vllm/model_executor/layers/fused_moe"
CFG = SimpleNamespace(additional_config={"hy4_flash_static_eplb": {}})
ROW = tuple((i + 37) % 512 for i in range(512))


def _core_function(path, owner, name):
    # Execute the pinned runner/router methods themselves with local CPU spies.
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == owner)
    method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == name)
    ns = {"SharedExpertsOrder": SimpleNamespace(NO_OVERLAP=0), "torch": torch}
    exec("from __future__ import annotations\n" + ast.unparse(method), ns)
    return ns[name]


class _Router:
    def select_experts(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
        self.call = (topk_indices_dtype, input_ids)
        return hidden_states, router_logits


def _runner():
    method = SimpleNamespace(is_monolithic=False, _runner_owned=True)
    return SimpleNamespace(router=_Router(), routed_experts=SimpleNamespace(quant_method=method))


@unittest.skipUnless(torch is not None, "CPU torch required")
class StaticRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = ModuleType("_flash_route_test")
        package.__path__ = [str(FLASH)]
        sys.modules[package.__name__] = package
        cls.route = importlib.import_module(package.__name__ + ".flash_static_routing")
        cls.phase = importlib.import_module(package.__name__ + ".deepep1536_phase")

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules):
            if name == "_flash_route_test" or name.startswith("_flash_route_test."):
                del sys.modules[name]

    def install_context(self):
        self.context = SimpleNamespace(is_padding=None)
        self.vllm = ModuleType("vllm")
        self.vllm.envs = SimpleNamespace(VLLM_MOE_SKIP_PADDING=True)
        forward = ModuleType("vllm.forward_context")
        forward.get_forward_context = lambda: self.context
        # Restore only the two stubs. Restoring all of sys.modules can unload
        # unrelated lazily loaded Torch/Triton extensions.
        for name, module in (("vllm", self.vllm), ("vllm.forward_context", forward)):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module

    def bind(self, runner, decoder, counter=None, layer=1):
        with (patch.object(self.route, "recording_for", return_value=counter is not None),
              patch.object(self.route, "placement_for", return_value=ROW) as placement,
              patch.object(self.route, "get_counter", return_value=counter) as counters):
            self.route.bind_static_routing(
                runner, CFG, f"model.layers.{layer}.mlp", "cpu", decoder=decoder,
            )
            if counter is None:
                placement.assert_called_once_with(CFG, layer)
                counters.assert_not_called()
            else:
                counters.assert_called_once_with(CFG, layer, "cpu")
                placement.assert_not_called()

    def test_default_disabled_and_draft_not_modified(self):
        runner = _runner()
        self.route.bind_static_routing(runner, SimpleNamespace(), "", "cpu", decoder=False)
        for prefix in ("dfly.model.layers.2.mlp", "draft_model.layers.2.mlp"):
            self.route.bind_static_routing(runner, CFG, prefix, "cpu", decoder=True)
        self.assertEqual(vars(runner.router), {})
        for prefix in ("model.layers.0.mlp", "model.layers.42.mlp", "bad"):
            with self.assertRaises(ValueError):
                self.route.bind_static_routing(runner, CFG, prefix, "cpu", decoder=False)

    def test_placement_preserves_weights_slots_dtype_negatives_and_empty(self):
        for decoder, dtype in ((False, torch.int32), (True, torch.int64)):
            runner = _runner()
            self.bind(runner, decoder, layer=41 if decoder else 1)
            weights = torch.rand((2, 4))
            ids = torch.tensor([[0, 511], [-1, -9], [31, 32], [102, 473]], dtype=dtype).T
            original = ids.clone()
            w, new = runner.router.select_experts(weights, ids, dtype, input_ids=weights)
            self.assertIs(w, weights)
            self.assertIs(runner.router.call[1], weights)
            self.assertEqual(runner.router.call[0], dtype)
            self.assertTrue(torch.equal(ids, original))
            self.assertEqual(new.dtype, dtype)
            self.assertEqual(new.tolist(), [[37, -1, 68, 139], [36, -9, 69, 510]])
            self.assertEqual(runner.router.select_experts(weights[:0], ids[:0])[1].shape, (0, 4))
            # Model expert outputs index by logical expert. Physical-to-logical
            # checkpoint loading plus the inverse route must cancel exactly.
            experts = torch.randn(512, 8)
            placed = torch.empty_like(experts)
            placed[list(ROW)] = experts
            self.assertTrue(torch.equal(placed[new[new >= 0]], experts[ids[ids >= 0]]))
            with self.assertRaises(RuntimeError):
                self.bind(runner, decoder)

    def test_only_real_rows_counted_and_ll_mask_is_live(self):
        self.install_context()
        for decoder in (False, True):
            runner = _runner()
            counter = torch.zeros(513, dtype=torch.int64)
            self.bind(runner, decoder, counter, layer=41)
            active = torch.tensor(True)
            if decoder:  # LL binds once the model has been loaded.
                runner.routed_experts.quant_method._active_mask = active
            weights = torch.rand(3, 2)
            ids = torch.tensor([[0, 511], [15, 5], [-4, 0]])
            self.context.is_padding = torch.tensor([False, True, False])
            w, routed = runner.router.select_experts(weights, ids)
            self.assertIs(w, weights)
            self.assertIs(routed, ids)
            self.assertEqual(ids.tolist(), [[0, 511], [15, 5], [-4, 0]])
            self.assertEqual(counter[[0, 1, 512]].tolist(), [3, 2, 1])
            self.assertEqual(int(counter.sum()), 6)
            self.context.is_padding.logical_not_()
            active.fill_(False)
            runner.router.select_experts(weights, ids)
            self.assertEqual(counter[[6, 16]].tolist(), [0, 0] if decoder else [1, 1])
            self.assertEqual(int(counter[0]), 9 if decoder else 7)
            self.assertEqual(int(counter.sum()), 12)

    def test_ll_eager_idle_and_missing_masks(self):
        self.install_context()
        runner = _runner()
        counter = torch.zeros(513, dtype=torch.int64)
        self.vllm.envs.VLLM_MOE_SKIP_PADDING = False
        with self.assertRaises(RuntimeError):
            self.bind(runner, True, counter)
        self.vllm.envs.VLLM_MOE_SKIP_PADDING = True
        self.bind(runner, True, counter)
        ids = torch.tensor([[7, 8]])
        with self.phase.request_scope(dummy_run=True):
            runner.router.select_experts(ids.float(), ids)
        self.assertEqual(int(counter[0]), 2)
        self.assertEqual(int(counter[1:].sum()), 0)
        with self.phase.request_scope(dummy_run=False):
            self.phase.set_active(1)
            with self.assertRaises(RuntimeError):
                runner.router.select_experts(ids.float(), ids)

    @unittest.skipUnless((CORE / "runner/moe_runner.py").is_file(), "Core source unavailable")
    def test_core_select_and_modular_dispatch(self):
        select = _core_function(CORE / "router/fused_moe_router.py", "FusedMoERouter", "select_experts")
        apply = _core_function(CORE / "runner/moe_runner.py", "MoERunner", "_apply_quant_method")
        for decoder in (False, True):
            runner = _runner()
            router = runner.router
            router._select_experts = router.select_experts
            router.select_experts = select.__get__(router)
            router._routing_replay_out = torch.zeros((1, 3), dtype=torch.int16)
            runner._maybe_apply_shared_experts = lambda *_: None
            runner._shared_experts = None
            runner._quant_method = runner.routed_experts.quant_method
            runner._quant_method.topk_indices_dtype = torch.int64
            runner.routed_experts.forward_modular = lambda **kw: kw
            self.bind(runner, decoder)
            weights = torch.rand(1, 3)
            ids = torch.tensor([[0, -1, 511]])
            _, received = apply(runner, weights, ids, None)
            self.assertIs(received["topk_weights"], weights)
            self.assertEqual(received["topk_ids"].tolist(), [[37, -1, 36]])
            self.assertEqual(router._routing_replay_out.tolist(), ids.tolist())

    def test_traced_counter_masks_change_without_recapture(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        route = self.route

        def step(ids, table, padding, active, counter):
            route.record_counts(counter, route._calibration_ids(ids, padding, active))
            return route._physical_ids(ids, table)

        inputs = (torch.tensor([[2, -1], [3, 4]]), torch.tensor(ROW),
                  torch.ones(2, dtype=torch.bool), torch.tensor(False),
                  torch.zeros(513, dtype=torch.int64))
        traced = make_fx(step)(*inputs)
        _, _, padding, active, counter = inputs
        counter.zero_()
        active.fill_(True)
        padding[1] = False
        self.assertEqual(traced(*inputs).tolist(), [[39, -1], [40, 41]])
        self.assertEqual(counter[[0, 4, 5]].tolist(), [2, 1, 1])
        active.fill_(False)
        traced(*inputs)
        self.assertEqual(counter[[0, 4, 5]].tolist(), [6, 1, 1])


if __name__ == "__main__":
    unittest.main()
