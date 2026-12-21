# SPDX-License-Identifier: Apache-2.0
"""CPU-only binding checks. See test_hyv4_flash_fused_routing_hcu for device tests."""

import importlib
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
SWITCH = "HCU_HY4_FLASH_D4_FUSED_ROUTER"


class Quant:
    pass


class Router:
    global_num_experts, top_k = 512, 16
    num_expert_group = topk_group = 1
    scoring_func = "sigmoid"
    renormalize = True
    routed_scaling_factor = 3.998
    num_fused_shared_experts = 0
    skip_padding = False

    def _compute_routing(self, hidden, logits, indices_type, *, input_ids=None):
        return input_ids


class Tensor:
    is_cuda = True
    device = "cuda"

    def __init__(self, shape, dtype, device="cuda"):
        self.shape, self.ndim, self.dtype = shape, len(shape), dtype

    def is_contiguous(self):
        return True


class D4RouterTests(unittest.TestCase):
    def setUp(self):
        # Exercise the real TP/DP DFly and Mooncake predicates in an isolated
        # package without importing the device plugin or initializing torch.
        package = ModuleType("_flash_d4_test")
        package.__path__ = [str(ROOT / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash")]
        self.props = NS(gcnArchName="gfx936:xnack-", multi_processor_count=80)
        self.capture = Mock(return_value=False)
        self.compiling = Mock(return_value=False)
        self.gate = Mock()
        self.envs = NS(VLLM_BATCH_INVARIANT=False)
        model = NS(hf_text_config=NS(model_type="hy_v4_flash"), enforce_eager=False,
                   dtype="torch.bfloat16", quantization="compressed-tensors")
        self.p = NS(tensor_parallel_size=2, pipeline_parallel_size=1,
                    data_parallel_size=2, data_parallel_size_local=2, data_parallel_rank=0,
                    prefill_context_parallel_size=1, decode_context_parallel_size=1,
                    enable_expert_parallel=False, enable_eplb=False, enable_elastic_ep=False,
                    all2all_backend="allgather_reducescatter")
        self.cfg = NS(
            model_config=model, parallel_config=self.p,
            additional_config=dict(hy4_flash_tp_dp=True, hy4_flash_tp_dp_graph=True),
            attention_config=NS(hisparse_config=None),
            cache_config=NS(cache_dtype="fp8_ds_mla"),
            compilation_config=NS(cudagraph_mode=NS(name="FULL_AND_PIECEWISE")),
            scheduler_config=NS(max_num_seqs=32, max_num_batched_tokens=192),
            speculative_config=NS(method="dfly", num_speculative_tokens=5,
                                  target_model_config=model, target_parallel_config=self.p,
                                  draft_model_config=NS(enforce_eager=False), enforce_eager=False,
                                  rejection_sample_method="standard", kv_cache_dtype="fp8_ds_mla"),
            kv_transfer_config=NS(kv_connector="MooncakeConnector", kv_connector_module_path=None,
                                  kv_role="kv_consumer"),
            offload_config=NS(uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)),
        )
        modules = {
            package.__name__: package,
            "_flash_d4_test.aiter_w4a8_moe": NS(HYV4FlashAiterW4A8Config=Quant),
            "_flash_d4_test.sigmoid_gate": NS(flash_sigmoid_gate=self.gate),
            "torch": NS(Tensor=Tensor, empty=Tensor, float32="fp32", bfloat16="bf16", int32="i32",
                        compiler=NS(is_compiling=self.compiling),
                        cuda=NS(is_available=lambda: True, get_device_properties=lambda: self.props,
                                is_current_stream_capturing=self.capture)),
            "vllm": NS(envs=self.envs),
            "vllm.config": NS(get_current_vllm_config=lambda: self.cfg),
            "vllm.logger": NS(init_logger=Mock()),
            "vllm.forward_context": NS(get_forward_context=Mock(), is_forward_context_available=Mock()),
            "vllm.model_executor.layers.fused_moe.router.grouped_topk_router":
                NS(GroupedTopKRouter=Router),
        }
        flags = {f"HCU_HY4_FLASH_EXPERIMENTAL_{name}": "1" for name in
                 ("PD", "PARALLEL_PD", "PARALLEL_PD_GRAPH", "TP_DP_DFLY", "PD_DFLY")}
        flags[SWITCH] = "1"
        for context in (patch.dict(sys.modules, modules), patch.dict(os.environ, flags)):
            context.start()
            self.addCleanup(context.stop)
        self.target = importlib.import_module("_flash_d4_test.fused_routing")

    def bind(self):
        router = Router()
        router.e_score_correction_bias = Tensor((512,), "fp32")
        self.target.bind_native_fused_router(router, Quant())
        return router

    def check_original(self):
        router = self.bind()
        self.assertIs(router._compute_routing.__func__, Router._compute_routing)
        self.assertFalse(hasattr(router, "_hcu_d4_router_capture_rows"))

    def test_default_off_and_tp4_unchanged(self):
        del os.environ[SWITCH]
        self.check_original()
        for value in ("0", "true", "1"):
            os.environ[SWITCH] = value
            if value != "1":
                self.check_original()
            with (patch.object(self.p, "tensor_parallel_size", 4),
                  patch.object(self.p, "data_parallel_size", 1)):
                router = self.bind()
                self.assertIs(router._compute_routing.__func__, self.target._compute_routing)
                self.assertFalse(hasattr(router, "_hcu_d4_router_capture_rows"))

    def test_d4_rejects_unqualified_workers(self):
        cfg = self.cfg
        for owner, key, value in (
            (self.p, "data_parallel_size", 4), (self.p, "data_parallel_size_local", 1),
            (self.p, "enable_expert_parallel", True), (self.p, "enable_eplb", True),
            (self.p, "prefill_context_parallel_size", 2), (self.p, "decode_context_parallel_size", 2),
            (cfg, "speculative_config", None), (cfg.speculative_config, "num_speculative_tokens", 4),
            (cfg.speculative_config, "enable_adaptive_verification", True),
            (cfg.speculative_config, "num_speculative_tokens_per_batch_size", [1, 5]),
            (cfg, "kv_transfer_config", None), (cfg.kv_transfer_config, "kv_role", "kv_producer"),
            (cfg.kv_transfer_config, "kv_connector", "other"), (cfg.cache_config, "cache_dtype", "auto"),
            (cfg.compilation_config.cudagraph_mode, "name", "PIECEWISE"),
            (cfg.attention_config, "hisparse_config", {}), (self.envs, "VLLM_BATCH_INVARIANT", True),
            (self.props, "multi_processor_count", 64), (self.props, "gcnArchName", "gfx938"),
        ):
            with self.subTest(key=key, value=value), patch.object(owner, key, value, create=True):
                self.check_original()

    def test_capture_reports_only_successful_fused_calls(self):
        router = self.bind()
        self.assertIs(router._compute_routing.__func__, self.target._compute_routing)
        self.assertIs(router._hcu_flash_fused_gate, self.gate)
        rows = router._hcu_d4_router_capture_rows
        hidden, logits = Tensor((48, 1536), "bf16"), Tensor((48, 512), "fp32")
        router._compute_routing(hidden, logits, "i32")
        self.assertEqual(rows, set())  # Eager warm-up.
        self.capture.reset_mock()
        self.capture.return_value = self.compiling.return_value = True
        router._compute_routing(hidden, logits, "i32")
        self.capture.assert_not_called()
        self.compiling.return_value = False
        token_ids = object()
        self.assertIs(router._compute_routing(hidden, logits, "i64", input_ids=token_ids), token_ids)
        self.assertEqual(rows, set())
        weights, ids = router._compute_routing(hidden, logits, "i32")
        self.gate.assert_called_with(logits, router.e_score_correction_bias, weights, ids, 3.998)
        self.target.bind_native_fused_router(router, Quant())
        self.assertEqual(router._hcu_d4_router_capture_rows, {48})
        self.assertEqual(self.bind()._hcu_d4_router_capture_rows, set())


if __name__ == "__main__":
    unittest.main()
