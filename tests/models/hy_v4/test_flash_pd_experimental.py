# SPDX-License-Identifier: Apache-2.0
"""CPU policy tests; these do not qualify KV transfer or model execution."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SOURCE = (Path(__file__).resolve().parents[3] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/pd_runtime.py")
SPEC = importlib.util.spec_from_file_location("flash_pd_runtime", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def config(*, dfly=False):
    parallel = NS(tensor_parallel_size=4, enable_expert_parallel=False,
                  data_parallel_size=1, pipeline_parallel_size=1,
                  prefill_context_parallel_size=1, decode_context_parallel_size=1)
    model = NS(enforce_eager=True, hf_text_config=NS(model_type="hy_v4_flash"))
    cfg = NS(
        kv_transfer_config=NS(kv_connector="MooncakeConnector",
                              kv_connector_module_path=None, kv_role="kv_producer"),
        parallel_config=parallel, speculative_config=None, model_config=model,
        use_v2_model_runner=True, lora_config=None,
        attention_config=NS(hisparse_config=None),
        cache_config=NS(cache_dtype="fp8_ds_mla", enable_prefix_caching=True),
        kernel_config=NS(moe_backend="aiter", ir_op_priority=NS(
            rms_norm=["native"], fused_add_rms_norm=["native"])),
    )
    if dfly:
        model.enforce_eager = False
        model.multimodal_config = NS(language_model_only=False,
            get_limit_per_prompt=lambda kind: int(kind == "image"))
        cfg.compilation_config = NS(mode=NS(name="VLLM_COMPILE"),
            cudagraph_mode=NS(name="FULL_AND_PIECEWISE"), cudagraph_mm_encoder=False)
        cfg.speculative_config = NS(method="dfly", num_speculative_tokens=5,
            enforce_eager=False, kv_cache_dtype="fp8_ds_mla",
            target_model_config=model, target_parallel_config=deepcopy(parallel))
    return cfg


class Admission(unittest.TestCase):
    def test_missing_transfer_is_inert_and_foreign_connector_is_rejected(self):
        cfg = config(dfly=True)
        cfg.kv_transfer_config.kv_connector = "ForeignConnector"
        with self.assertRaises(ValueError):
            MODULE.experimental_pd_enabled(cfg)
        cfg.kv_transfer_config = None
        self.assertFalse(MODULE.experimental_pd_enabled(cfg))

    def test_p_and_d_native_connector_and_original_config_unchanged(self):
        with patch.dict(os.environ, {}, clear=True):
            for dfly in (False, True):
                for role in ("kv_producer", "kv_consumer"):
                    with self.subTest(dfly=dfly, role=role):
                        cfg = config(dfly=dfly)
                        cfg.kv_transfer_config.kv_role = role
                        before = deepcopy(cfg)
                        self.assertTrue(MODULE.experimental_pd_enabled(cfg))
                        self.assertEqual(cfg, before)

    def test_unsupported_transport_and_execution_remain_closed(self):
        changes = (
            ("kv_transfer_config", "kv_connector", "NixlConnector"),
            ("kv_transfer_config", "kv_connector", "DecodeBenchConnector"),
            ("kv_transfer_config", "kv_connector_module_path", "hcu_vllm_das.hy4_pcp_mooncake"),
            ("kv_transfer_config", "kv_role", "kv_both"),
            ("parallel_config", "tensor_parallel_size", 8),
            ("parallel_config", "tensor_parallel_size", True),
            ("parallel_config", "pipeline_parallel_size", 2),
            ("parallel_config", "prefill_context_parallel_size", 16),
            ("parallel_config", "decode_context_parallel_size", 2),
            ("parallel_config", "data_parallel_size", 16),
            ("parallel_config", "enable_expert_parallel", True),
            ("parallel_config", "enable_dbo", True),
            ("parallel_config", "enable_eplb", True),
            ("parallel_config", "use_ubatching", True),
            ("attention_config", "hisparse_config", NS()),
            ("cache_config", "cache_dtype", "auto"),
            ("kernel_config", "moe_backend", "triton"),
            (None, "use_v2_model_runner", False),
            (None, "lora_config", NS()),
        )
        with patch.dict(os.environ, {}, clear=True):
            for parent, field, value in changes:
                with self.subTest(parent=parent, field=field):
                    cfg = config(dfly=True)
                    setattr(getattr(cfg, parent) if parent else cfg, field, value)
                    with self.assertRaises(ValueError):
                        MODULE.experimental_pd_enabled(cfg)

    def test_dfly_requires_exact_policy(self):
        self.assertTrue(MODULE.experimental_pd_enabled(config(dfly=True)))
        changes = (("num_speculative_tokens", 0), ("num_speculative_tokens", True),
                   ("method", "eagle"), ("enforce_eager", True),
                   ("kv_cache_dtype", "bfloat16"))
        with patch.dict(os.environ, {}, clear=True):
            for field, value in changes:
                with self.subTest(field=field):
                    cfg = config(dfly=True)
                    setattr(cfg.speculative_config, field, value)
                    with self.assertRaises(ValueError):
                        MODULE.experimental_pd_enabled(cfg)

    def test_matching_target_and_draft_do_not_need_exact_sizes(self):
        for tp, steps in ((1, 1), (2, 4), (8, 7)):
            cfg = config(dfly=True)
            cfg.parallel_config.tensor_parallel_size = tp
            cfg.speculative_config.target_parallel_config.tensor_parallel_size = tp
            cfg.speculative_config.num_speculative_tokens = steps
            self.assertTrue(MODULE.experimental_pd_enabled(cfg))

    def test_draft_cannot_hide_unsupported_target_owner(self):
        cfg = config(dfly=True)
        cfg.model_config = NS(enforce_eager=False,
                              hf_text_config=NS(model_type="hy_v4_dfly"))
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(MODULE.experimental_pd_enabled(cfg))
            for field, value in (("tensor_parallel_size", 8),
                                 ("enable_expert_parallel", True),
                                 ("pipeline_parallel_size", 2)):
                with self.subTest(field=field):
                    bad = deepcopy(cfg)
                    setattr(bad.speculative_config.target_parallel_config, field, value)
                    with self.assertRaises(ValueError):
                        MODULE.experimental_pd_enabled(bad)
            for kind in ("hy_v4", "hy_v4_dfly"):
                with self.subTest(kind=kind):
                    bad = deepcopy(cfg)
                    bad.speculative_config.target_model_config.hf_text_config.model_type = kind
                    with self.assertRaisesRegex(ValueError, "target identity"):
                        MODULE.experimental_pd_enabled(bad)

    def test_graph_and_native_norm_requirements(self):
        changes = (("compilation_config", "cudagraph_mode", NS(name="FULL")),
                   ("compilation_config", "cudagraph_mm_encoder", True),
                   ("cache_config", "enable_prefix_caching", False),
                   ("model_config", "enforce_eager", True))
        with patch.dict(os.environ, {}, clear=True):
            for parent, field, value in changes:
                with self.subTest(parent=parent, field=field):
                    cfg = config(dfly=True)
                    setattr(getattr(cfg, parent), field, value)
                    with self.assertRaises(ValueError):
                        MODULE.experimental_pd_enabled(cfg)
            for name in ("rms_norm", "fused_add_rms_norm"):
                cfg = config(dfly=True)
                setattr(cfg.kernel_config.ir_op_priority, name, ["vllm_c", "native"])
                with self.assertRaises(ValueError):
                    MODULE.experimental_pd_enabled(cfg)


if __name__ == "__main__":
    unittest.main()
