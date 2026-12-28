# SPDX-License-Identifier: Apache-2.0
"""Check that only the owned target/draft construction delegates to Adapter."""

from contextlib import ExitStack
from dataclasses import dataclass, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension" / "src" / "hcu_vllm_das"
          / "models" / "hy_v4_flash" / "hisparse_planner_compat.py")
MODULE = spec_from_file_location("_hisparse_admission_under_test.planner", SOURCE)
PLANNER = module_from_spec(MODULE)
MODULE.loader.exec_module(PLANNER)
_ADAPTER = "hcu_adapter.kernels.hisparse"
_CONFIG = "_hisparse_admission_under_test.hisparse_config_compat"


@dataclass(frozen=True)
class ResolvedConfig:
    top_k: int
    device_buffer_size: int
    max_union_rows: int
    eager_host_mirror: bool = True


TARGET = ResolvedConfig(2048, 14336, 12288)
DRAFT = ResolvedConfig(2176, 15232, 13056)


class TestHiSparseResidencyAdmission(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.device = SimpleNamespace(type="cuda", index=3)
        self.properties = SimpleNamespace(gcnArchName="gfx936:sramecc+", multi_processor_count=80)
        self.cfg = SimpleNamespace(
            admitted=True,
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
            speculative_config=SimpleNamespace(
                num_speculative_tokens=5,
                draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(
                    target_index_topk=2048, context_local_window=0,
                )),
            ),
        )
        self.current_config = self.cfg
        self.stock = Mock(side_effect=lambda device, cfg: self.calls.append(("stock", device.index, cfg)))
        self.query = Mock(side_effect=lambda *geometry: self.calls.append(geometry))
        self.validator = Mock()
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda i: self.properties)),
            "vllm.config": SimpleNamespace(get_current_vllm_config_or_none=lambda: self.current_config),
            _ADAPTER: SimpleNamespace(validate_hisparse_residency_capacity=self.query),
            _CONFIG: SimpleNamespace(_graph_requested=lambda cfg, **_: cfg.admitted,
                                     validate_hisparse_runtime=self.validator),
        }
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(patch.object(PLANNER, "check_health", return_value={}))
        self.check = PLANNER._make_residency_check(self.stock, ResolvedConfig)

    def test_only_graph_resident_readers_require_dfly(self):
        cfg = SimpleNamespace(
            admitted=True, kv_transfer_config=object(), speculative_config=None,
            max_model_len=131072, model_config=SimpleNamespace(original_max_model_len=131072),
        )
        with patch.object(PLANNER, "_host_bytes", return_value=1 << 30):
            for final in (False, True):
                with self.subTest(final=final):
                    cfg.admitted = True
                    with self.assertRaisesRegex(ValueError, "DFly"):
                        PLANNER.validate_config_scope(cfg, final=final)
                    cfg.admitted = False
                    PLANNER.validate_config_scope(cfg, final=final)
            cfg.admitted = True
            cfg.speculative_config = dict(method="dfly", num_speculative_tokens=7,
                                          enforce_eager=False, kv_cache_dtype="fp8_ds_mla")
            PLANNER.validate_config_scope(cfg)

    def test_ordinary_and_unrelated_constructors_retain_stock_check(self):
        self.check(self.device, TARGET)
        with PLANNER.hisparse_residency_scope(SimpleNamespace(admitted=False)):
            self.check(self.device, TARGET)
        with PLANNER.hisparse_residency_scope(self.cfg):
            self.check(self.device, DRAFT)
            self.properties.gcnArchName = "gfx938"
            self.check(self.device, TARGET)
        self.assertEqual(self.calls, [
            ("stock", 3, TARGET), ("stock", 3, TARGET),
            ("stock", 3, DRAFT), ("stock", 3, TARGET),
        ])

    def test_target_and_draft_use_exact_provider_geometry(self):
        with PLANNER.hisparse_residency_scope(self.cfg):
            self.check(self.device, TARGET)
            draft_cfg = SimpleNamespace(admitted=False)
            with PLANNER.hisparse_residency_scope(self.cfg, construction_config=draft_cfg, draft=True):
                self.check(self.device, DRAFT)
                self.current_config = draft_cfg
                self.check(self.device, DRAFT)
            self.current_config = self.cfg
            self.check(self.device, replace(TARGET, max_union_rows=1))
        self.check(self.device, TARGET)
        self.assertEqual(self.calls, [
            (3, 14336, 12288), ("stock", 3, DRAFT), (3, 15232, 13056), (3, 14336, 13056),
            ("stock", 3, replace(TARGET, max_union_rows=1)), ("stock", 3, TARGET),
        ])
        self.assertEqual(self.validator.call_count, 2)

    def test_provider_follows_verifier_width_and_target_stride(self):
        spec = self.cfg.speculative_config
        for steps in (1, 5, 7):
            with self.subTest(steps=steps):
                self.calls.clear()
                spec.num_speculative_tokens = steps
                width = steps + 1
                target = ResolvedConfig(2048, 2048 * (width + 1), 2048 * width)
                draft = ResolvedConfig(2176, 2176 * (width + 1), 2176 * width)
                with PLANNER.hisparse_residency_scope(self.cfg):
                    self.check(self.device, target)
                    with PLANNER.hisparse_residency_scope(self.cfg, draft=True):
                        self.check(self.device, draft)
                self.assertEqual(self.calls, [
                    (3, target.device_buffer_size, target.max_union_rows),
                    (3, draft.device_buffer_size, draft.max_union_rows),
                    (3, target.device_buffer_size, draft.max_union_rows),
                ])

    def test_seven_steps_do_not_claim_stale_five_step_geometry(self):
        self.cfg.speculative_config.num_speculative_tokens = 7
        with PLANNER.hisparse_residency_scope(self.cfg):
            self.check(self.device, TARGET)
            with PLANNER.hisparse_residency_scope(self.cfg, draft=True):
                self.check(self.device, DRAFT)
        self.assertEqual(self.calls, [("stock", 3, TARGET), ("stock", 3, DRAFT)])

    def test_anchor_omits_one_query_but_still_reserves_verification_bonus(self):
        spec = self.cfg.speculative_config
        spec.num_speculative_tokens = 7
        hf = spec.draft_model_config.hf_config
        # At this boundary, seven draft queries round to 1152, eight to 1280.
        self.cfg.model_config.hf_text_config.index_topk = 1024
        hf.target_index_topk = 1024
        hf.context_local_window = 121
        hf.sample_from_anchor = True
        with PLANNER.hisparse_residency_scope(self.cfg, draft=True):
            self.check(self.device, ResolvedConfig(1152, 10368, 9216))
        self.assertEqual(self.calls, [(3, 10368, 9216), (3, 9216, 9216)])

    def test_reader_union_larger_than_target_fails_before_capacity_query(self):
        self.cfg.speculative_config.num_speculative_tokens = 7
        self.cfg.speculative_config.draft_model_config.hf_config.context_local_window = 256
        with self.assertRaisesRegex(ValueError, "union exceeds target"):
            with PLANNER.hisparse_residency_scope(self.cfg, draft=True):
                self.check(self.device, ResolvedConfig(2432, 21888, 19456))
        self.assertEqual(self.calls, [])

    def test_provider_failure_never_enters_stock_and_scope_resets(self):
        self.query.side_effect = ValueError("residency workspace unavailable")
        with self.assertRaisesRegex(ValueError, "workspace unavailable"):
            with PLANNER.hisparse_residency_scope(self.cfg):
                self.check(self.device, TARGET)
        self.check(self.device, TARGET)
        self.assertEqual(self.calls, [("stock", 3, TARGET)])

    def test_old_adapter_fails_for_the_admitted_geometry(self):
        with patch.dict(sys.modules, {_ADAPTER: SimpleNamespace()}):
            with self.assertRaisesRegex(RuntimeError, "requires the HCU residency capacity provider"):
                with PLANNER.hisparse_residency_scope(self.cfg):
                    self.check(self.device, TARGET)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
