"""Native PD admission boundaries; no transport or GPU execution is mocked in."""

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


SOURCE = (Path(__file__).resolve().parents[3] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/pd_runtime.py")
SPEC = importlib.util.spec_from_file_location("hcu_vllm_das.models.hy_v4_flash.flash_parallel_pd", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
FLAGS = {"HCU_HY4_FLASH_EXPERIMENTAL_PD": "1",
         "HCU_HY4_FLASH_EXPERIMENTAL_PARALLEL_PD": "1"}


def configuration(mode, tp, pp, dp):
    hf = NS(model_type="hy_v4_flash")
    additional = {}
    if mode in ("ll", "ht"):
        setattr(hf, "flash_deepep_native1536" if mode == "ll" else "flash_deepep_ht", True)
    else:
        additional["hy4_flash_tp_dp" if mode == "tp_dp" else "hy4_flash_pp"] = True
    return NS(
        model_config=NS(hf_text_config=hf, quantization="compressed-tensors",
            enforce_eager=True, multimodal_config=NS(language_model_only=True)),
        parallel_config=NS(tensor_parallel_size=tp, pipeline_parallel_size=pp,
            data_parallel_size=dp, data_parallel_size_local=dp, data_parallel_rank=0,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=mode in ("ll", "ht"),
            all2all_backend={"ll": "deepep_low_latency", "ht": "deepep_high_throughput"}.get(
                mode, "allgather_reducescatter")),
        additional_config=additional,
        kv_transfer_config=NS(kv_connector="MooncakeConnector", kv_connector_module_path=None,
            kv_role="kv_producer"),
        kernel_config=NS(moe_backend="deep_gemm" if mode in ("ll", "ht") else "aiter",
            ir_op_priority=NS(rms_norm=["native"], fused_add_rms_norm=["native"])),
        use_v2_model_runner=True, speculative_config=None, lora_config=None,
        attention_config=NS(hisparse_config=None), cache_config=NS(cache_dtype="fp8_ds_mla"))


class Admission(unittest.TestCase):
    def test_each_local_topology_and_role_retains_native_config(self):
        cases = [("ll", tp, 1, dp) for tp, dp in ((1, 4), (1, 8), (2, 2), (2, 4), (4, 2))]
        cases += [("ht", 2, 1, dp) for dp in (2, 4)]
        cases += [("tp_dp", tp, 1, dp) for tp, dp in ((2, 2), (2, 3), (2, 4), (4, 2))]
        cases += [("pp", tp, pp, 1) for tp, pp in ((1, 7), (2, 4), (4, 2))]
        with patch.dict(os.environ, FLAGS, clear=True):
            for mode, tp, pp, dp in cases:
                for role in ("kv_producer", "kv_consumer"):
                    with self.subTest(mode=mode, tp=tp, pp=pp, dp=dp, role=role):
                        cfg = configuration(mode, tp, pp, dp)
                        cfg.kv_transfer_config.kv_role = role
                        before = deepcopy(cfg)
                        self.assertTrue(MODULE.parallel_pd_enabled(cfg))
                        self.assertTrue(MODULE.experimental_pd_enabled(cfg))
                        self.assertEqual(cfg, before)

    def test_both_opt_ins_and_transfer_are_required(self):
        for flags in ({}, {list(FLAGS)[0]: "1"}, {list(FLAGS)[1]: "1"}):
            with self.subTest(flags=flags), patch.dict(os.environ, flags, clear=True):
                self.assertFalse(MODULE.parallel_pd_enabled(configuration("ll", 1, 1, 8)))
        cfg = configuration("ll", 1, 1, 8)
        cfg.kv_transfer_config = None
        with patch.dict(os.environ, FLAGS, clear=True):
            self.assertFalse(MODULE.parallel_pd_enabled(cfg))

    def test_modes_transport_layout_and_execution_cannot_be_mixed(self):
        mutations = (
            ("kv_transfer_config", "kv_connector", "NixlConnector"),
            ("kv_transfer_config", "kv_connector_module_path", "custom.connector"),
            ("kv_transfer_config", "kv_role", "kv_both"),
            ("parallel_config", "tensor_parallel_size", True),
            ("parallel_config", "tensor_parallel_size", 2),
            ("parallel_config", "data_parallel_size_local", 4),
            ("parallel_config", "data_parallel_rank", 8),
            ("parallel_config", "pipeline_parallel_size", 2),
            ("parallel_config", "prefill_context_parallel_size", 8),
            ("parallel_config", "decode_context_parallel_size", 2),
            ("parallel_config", "enable_dbo", True),
            ("parallel_config", "enable_eplb", True),
            ("parallel_config", "all2all_backend", "deepep_high_throughput"),
            ("parallel_config", "enable_expert_parallel", False),
            ("model_config", "enforce_eager", False),
            ("model_config", "quantization", "fp8"),
            ("model_config", "multimodal_config", NS(language_model_only=False)),
            ("cache_config", "cache_dtype", "auto"),
            ("kernel_config", "moe_backend", "aiter"),
            ("kernel_config", "ir_op_priority", NS(rms_norm=["vllm_c"], fused_add_rms_norm=["native"])),
            ("attention_config", "hisparse_config", NS()),
            (None, "speculative_config", NS(method="dfly")),
            (None, "lora_config", NS()),
            (None, "additional_config", {"hy4_flash_tp_dp": True}),
        )
        with patch.dict(os.environ, FLAGS, clear=True):
            for section, field, value in mutations:
                with self.subTest(section=section, field=field):
                    cfg = configuration("ll", 1, 1, 8)
                    setattr(getattr(cfg, section) if section else cfg, field, value)
                    with self.assertRaises(ValueError):
                        MODULE.parallel_pd_enabled(cfg)


if __name__ == "__main__":
    unittest.main()
