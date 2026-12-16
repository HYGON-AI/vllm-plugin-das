"""CPU admission checks; distributed and whole-model PCP need separate proof."""

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"
SPEC = importlib.util.spec_from_file_location("flash_pcp_policy", SOURCE / "pcp_runtime.py")
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


def configuration(tp=4, pcp=2):
    return NS(
        additional_config={"hy4_flash_pcp": True}, use_v2_model_runner=True,
        parallel_config=NS(tensor_parallel_size=tp, prefill_context_parallel_size=pcp,
            data_parallel_size=1, data_parallel_size_local=1, data_parallel_rank=0,
            pipeline_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=False, all2all_backend="allgather_reducescatter",
            eplb_config=NS(num_redundant_experts=0)),
        model_config=NS(dtype="torch.bfloat16", quantization="compressed-tensors",
            enforce_eager=False, enable_prompt_embeds=False,
            multimodal_config=NS(language_model_only=True),
            hf_text_config=NS(model_type="hy_v4_flash", hidden_size=3072,
                routed_expert_hidden_size=1536, moe_intermediate_size=1536,
                n_routed_experts=512, num_experts_per_tok=16)),
        kernel_config=NS(moe_backend="aiter", ir_op_priority=NS(
            rms_norm=["native"], fused_add_rms_norm=["native"])),
        cache_config=NS(cache_dtype="fp8_ds_mla", enable_prefix_caching=True),
        compilation_config=NS(mode=NS(name="VLLM_COMPILE"),
            cudagraph_mode=NS(name="FULL_AND_PIECEWISE"), cudagraph_mm_encoder=False),
        attention_config=NS(hisparse_config=None), speculative_config=None,
        lora_config=None, kv_transfer_config=None)


class PCPPolicy(unittest.TestCase):
    def test_reviewed_planner_modules_require_pcp_and_reject_hisparse(self):
        name = "vllm.v1.worker.utils"
        digest = policy._PLANNER_ABI[name]
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(policy.reviewed_planner_abi(name, digest))
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            self.assertTrue(policy.reviewed_planner_abi(name, digest))
            self.assertFalse(policy.reviewed_planner_abi(name, "unreviewed"))
            self.assertFalse(policy.reviewed_planner_abi("foreign", digest))
            with patch.dict("os.environ", {"HCU_VLLM_HY4_HISPARSE": "1"}):
                self.assertFalse(policy.reviewed_planner_abi(name, digest))

    def test_separate_decoder_recognizes_backport_without_enabling_pcp(self):
        name = "vllm.v1.worker.utils"
        digest = policy._PLANNER_ABI[name]
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY": "1"}, clear=True):
            self.assertTrue(policy.reviewed_planner_abi(name, digest))
            self.assertFalse(policy.requested(configuration()))
            self.assertFalse(policy.reviewed_planner_abi(name, "unreviewed"))
            with patch.dict("os.environ", {"HCU_VLLM_HY4_HISPARSE": "1"}):
                self.assertFalse(policy.reviewed_planner_abi(name, digest))

    def test_both_opt_ins_are_required_and_existing_config_is_unchanged(self):
        config = configuration()
        before = deepcopy(config)
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(policy.enabled(config))
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            config.additional_config.clear()
            self.assertFalse(policy.enabled(config))
            config.additional_config["hy4_flash_pcp"] = True
            self.assertTrue(policy.enabled(config))
        self.assertEqual(config, before)

    def test_eight_card_topologies(self):
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            for tp, pcp in ((4, 2), (2, 4), (1, 8)):
                with self.subTest(tp=tp, pcp=pcp):
                    self.assertTrue(policy.enabled(configuration(tp, pcp)))
            for tp, pcp in ((8, 2), (4, 4), (2, 2), (8, 1), (True, 8)):
                with self.subTest(tp=tp, pcp=pcp), self.assertRaises(ValueError):
                    policy.enabled(configuration(tp, pcp))

    def test_unimplemented_combinations_stay_rejected(self):
        changes = [
            ("parallel_config", "enable_expert_parallel", True),
            ("parallel_config", "data_parallel_size", 2),
            ("parallel_config", "pipeline_parallel_size", 2),
            ("parallel_config", "decode_context_parallel_size", 2),
            ("parallel_config", "enable_eplb", True),
            ("parallel_config", "use_sequence_parallel_moe", True),
            ("model_config", "enforce_eager", True),
            ("model_config", "multimodal_config", NS(language_model_only=False)),
            ("kernel_config", "moe_backend", "deep_gemm"),
            ("cache_config", "enable_prefix_caching", False),
            ("attention_config", "hisparse_config", NS()),
        ]
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            for section, field, value in changes:
                config = configuration()
                setattr(getattr(config, section), field, value)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    policy.enabled(config)
            config = configuration()
            config.speculative_config = NS(method="dfly")
            with self.assertRaisesRegex(ValueError, "separate D server"):
                policy.enabled(config)

    def test_pd_requires_the_pcp_aware_producer(self):
        config = configuration()
        config.kv_transfer_config = NS(kv_connector="MooncakeConnector",
            kv_connector_module_path="hcu_vllm_das.hy4_pcp_mooncake", kv_role="kv_producer")
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            with self.assertRaises(ValueError):
                policy.enabled(config)
            with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PD": "1"}):
                self.assertTrue(policy.enabled(config))
                config.kv_transfer_config.kv_role = "kv_consumer"
                with self.assertRaises(ValueError):
                    policy.enabled(config)
                config.kv_transfer_config.kv_role = "kv_producer"
                for module in (None, "foreign.MooncakeConnector"):
                    config.kv_transfer_config.kv_connector_module_path = module
                    with self.assertRaisesRegex(ValueError, "PCP-aware Mooncake"):
                        policy.enabled(config)

    def test_rocm_piecewise_graph_is_retained_but_eager_is_rejected(self):
        config = configuration()
        with patch.dict("os.environ", {"HCU_HY4_FLASH_EXPERIMENTAL_PCP": "1"}, clear=True):
            config.compilation_config.cudagraph_mode.name = "PIECEWISE"
            self.assertTrue(policy.enabled(config))
            config.compilation_config.cudagraph_mode.name = "NONE"
            with self.assertRaises(ValueError):
                policy.enabled(config)


if __name__ == "__main__":
    unittest.main()
