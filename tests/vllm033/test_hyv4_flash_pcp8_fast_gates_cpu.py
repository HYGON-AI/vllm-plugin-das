# SPDX-License-Identifier: Apache-2.0
"""CPU checks that the paired192 P fast paths gate EP4 and EP8 explicitly."""
import ast
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adapter_extension/src"))
from hcu_vllm_das.models.hy_v4_flash import (
    indexpool_deepgemm, packed_ids, pcp_index_step,
)
from hcu_vllm_das.models.hy_v4_flash.indexpool_dynamic_gate import (
    ep8_producer, small_producer,
)


def config(pcp):
    return NS(
        additional_config=dict(hyv4_flash_dynamic_indexpool=True,
            hy4_flash_pcp=True, hy4_flash_pcp_ep_ht=True,
            hy4_flash_megamoe=True, hyv4_flash_engram_ep8=(pcp == 8),
            hy4_flash_supernode16=(pcp == 16),
            hyv4_flash_engram_ep4=(pcp == 4),
            hyv4_flash_fused_swa=True, hyv4_flash_swa_k512=True),
        parallel_config=NS(enable_expert_parallel=True, tensor_parallel_size=1,
            data_parallel_size=1, pipeline_parallel_size=1,
            decode_context_parallel_size=1, prefill_context_parallel_size=pcp,
            use_ubatching=False),
        kv_transfer_config=NS(kv_role="kv_producer"),
        attention_config=NS(hisparse_config=None),
        cache_config=NS(cache_dtype="fp8_ds_mla"),
        speculative_config=None, use_v2_model_runner=True,
    )


def _extract(module_name, function_name, *, class_name=None):
    source = (ROOT / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash"
              / module_name).read_text()
    tree = ast.parse(source)
    body = tree.body
    if class_name:
        body = next(node.body for node in body
                    if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in body
                if isinstance(node, ast.FunctionDef) and node.name == function_name)
    namespace = dict(os=os, torch=torch, is_hcu_platform=lambda: True,
                     small_producer=small_producer)
    exec(compile(ast.Module(body=[node], type_ignores=[]), module_name, "exec"),
         namespace)
    return namespace[function_name]


def test_swa_and_sparse_fast_paths():
    fused = _extract("swa.py", "_fused_swa_enabled")
    k512 = _extract("sparse_backend.py", "_allow_pcp_swa_k512",
                    class_name="FlashSparseImpl")
    h32 = _extract("sparse_backend.py", "_configure_supernode_fp8",
                   class_name="FlashSparseImpl")
    window = NS(num_heads=64, kv_cache_dtype="fp8_ds_mla",
                _hcu_ops=NS(source="flash_mla.flash_mla_interface"))
    dense = NS(num_heads=32, kv_cache_dtype="fp8_ds_mla",
               _hcu_ops=NS(source="flash_mla.flash_mla_interface"),
               _hcu_p_h32=False)
    with patch.dict(os.environ, {"HCU_HY4_FLASH_EXPERIMENTAL_EP4": "1",
                                "HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8": "1",
                               "HCU_HY4_FLASH_P_H32": "1"}):
        for pcp in (4, 8, 16):
            cfg = config(pcp)
            assert fused(cfg)
            assert k512(window, cfg)
            h32(dense, cfg, True)
            assert dense._hcu_p_h32
        cfg = config(4)
        cfg.additional_config["hyv4_flash_engram_ep4"] = False
        assert not fused(cfg) and not k512(window, cfg)
        cfg = config(8)
        cfg.additional_config["hyv4_flash_engram_ep8"] = False
        assert not fused(cfg) and not k512(window, cfg)
        dense._hcu_p_h32 = False
        h32(dense, cfg, True)
        assert not dense._hcu_p_h32


def test_index_step_and_deepgemm_gate():
    layers = ["full_attention"] * 12 + ["sliding_attention"] * 30
    indexer = NS(use_mx_scales=False, varlen=False, num_heads=16, ratio=4,
                 group_budget=511)
    runtime_name = "hcu_vllm_das.models.hy_v4_flash.runtime"
    fake_runtime = ModuleType(runtime_name)
    fake_runtime.is_hcu_platform = lambda: True
    fake_deepgemm = ModuleType("deepgemm")
    fake_deepgemm.fp8_fp4_paged_mqa_logits = lambda *args: None
    fake_deepgemm.get_paged_mqa_logits_metadata = lambda *args: None
    with patch.dict(os.environ, {"HCU_HY4_FLASH_EXPERIMENTAL_EP4": "1",
                                "HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8": "1",
                               "HY4_P_INDEX_STEP": "1", "HY4_P_DG_MQA": "prefix"}), \
         patch.dict(sys.modules, {runtime_name: fake_runtime,
                                  "deepgemm": fake_deepgemm}), \
         patch.object(torch.cuda, "is_available", return_value=True), \
         patch.object(torch.cuda, "current_device", return_value=0), \
         patch.object(torch.cuda, "get_device_properties",
                      return_value=NS(gcnArchName="gfx938")):
        for pcp in (4, 8, 16):
            cfg = config(pcp)
            assert pcp_index_step.resolve_order(
                cfg, layers, "layers.0.self_attn.indexer") == (0, 12)
            assert indexpool_deepgemm.resolve_deepgemm(cfg, indexer) == (
                fake_deepgemm.get_paged_mqa_logits_metadata,
                fake_deepgemm.fp8_fp4_paged_mqa_logits)
        cfg = config(8)
        cfg.additional_config["hyv4_flash_engram_ep8"] = False
        assert not ep8_producer(cfg)
        try:
            pcp_index_step.resolve_order(cfg, layers,
                                         "layers.0.self_attn.indexer")
        except ValueError:
            pass
        else:
            raise AssertionError("unopted P8 IndexStep accepted")
        try:
            indexpool_deepgemm.resolve_deepgemm(cfg, indexer)
        except ValueError:
            pass
        else:
            raise AssertionError("unopted P8 DeepGEMM accepted")


def test_packed_ids_registration_gate():
    calls = []
    bridge = ModuleType("hcu_adapter.bridges.vllm_model_load")
    bridge.require_post_model_load = lambda cfg: calls.append("require")
    bridge.register_post_model_load = lambda name, fn: calls.append(name)
    env = ModuleType("hcu_vllm_das.environment")
    env.custom_ops_enabled = lambda: True
    supernode = ModuleType("hcu_vllm_das.models.hy_v4_flash.supernode16")
    supernode.enabled = lambda cfg: cfg.parallel_config.prefill_context_parallel_size == 16
    with patch.dict(sys.modules, {
            "hcu_adapter": ModuleType("hcu_adapter"),
            "hcu_adapter.bridges": ModuleType("hcu_adapter.bridges"),
            "hcu_adapter.bridges.vllm_model_load": bridge,
            "hcu_vllm_das.environment": env,
            "hcu_vllm_das.models.hy_v4_flash.supernode16": supernode}), \
         patch.dict(os.environ, {"HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8": "1"}):
        packed_ids.prepare_prefill(config(8))
        assert calls == ["require", "hy4-flash-prefill-packed-ids"]
        calls.clear()
        cfg = config(8)
        cfg.additional_config["hyv4_flash_engram_ep8"] = False
        packed_ids.prepare_prefill(cfg)
        assert calls == []


if __name__ == "__main__":
    test_swa_and_sparse_fast_paths()
    test_index_step_and_deepgemm_gate()
    test_packed_ids_registration_gate()
    print("PCP8_FAST_GATES_CPU_PASS")
