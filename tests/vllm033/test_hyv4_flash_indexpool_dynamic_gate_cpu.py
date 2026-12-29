# SPDX-License-Identifier: Apache-2.0
"""CPU-only admission checks for P8/P16 runtime-scalar IndexPool."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import os


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/"
          "hcu_vllm_das/models/hy_v4_flash/indexpool_dynamic_gate.py")
spec = importlib.util.spec_from_file_location("indexpool_dynamic_gate", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config(pcp, **extra):
    return NS(
        additional_config={"hyv4_flash_dynamic_indexpool": True,
                           "hy4_flash_pcp": True,
                           "hy4_flash_pcp_ep_ht": True,
                           "hy4_flash_megamoe": True,
                           **extra},
        parallel_config=NS(enable_expert_parallel=True, tensor_parallel_size=1,
                           data_parallel_size=1, pipeline_parallel_size=1,
                           decode_context_parallel_size=1,
                           prefill_context_parallel_size=pcp),
        kv_transfer_config=NS(kv_role="kv_producer"),
    )


def test_p16_unchanged():
    cfg = config(16, hy4_flash_supernode16=True)
    assert module.dynamic_indexpool_topology(cfg) == "pcp16"
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) == "pcp16"
    cfg.additional_config["hyv4_flash_dynamic_indexpool"] = False
    assert module.dynamic_indexpool_topology(cfg) is None


def test_p8_requires_all_gates():
    cfg = config(8, hyv4_flash_engram_ep8=True)
    assert module.dynamic_indexpool_topology(cfg) is None
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) == "pcp8"
    for key, value in (("hyv4_flash_engram_ep8", False),
                       ("hyv4_flash_engram_ep16", True),
                       ("hy4_flash_supernode16", True),
                       ("hy4_flash_pcp", False),
                       ("hy4_flash_pcp_ep_ht", False),
                       ("hy4_flash_megamoe", False)):
        trial = config(8, hyv4_flash_engram_ep8=True)
        trial.additional_config[key] = value
        assert module.dynamic_indexpool_topology(trial, ep8_opt_in=True) is None
    cfg.parallel_config.prefill_context_parallel_size = 16
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) is None


def test_ep8_environment_opt_in():
    cfg = config(8, hyv4_flash_engram_ep8=True)
    with patch.dict(os.environ, {}, clear=True):
        assert module.ep8_producer(cfg) is False
    with patch.dict(os.environ, {"HCU_HY4_FLASH_DYNAMIC_INDEXPOOL_EP8": "1"}):
        assert module.ep8_producer(cfg) is True
        cfg.additional_config["hy4_flash_pcp_ep_ht"] = False
        assert module.ep8_producer(cfg) is False


def test_common_rejections():
    cfg = config(8, hyv4_flash_engram_ep8=True)
    cfg.kv_transfer_config.kv_role = "kv_consumer"
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) is None

    cfg.kv_transfer_config.kv_role = "kv_producer"
    cfg.parallel_config.tensor_parallel_size = 2
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) is None
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.enable_expert_parallel = False
    assert module.dynamic_indexpool_topology(cfg, ep8_opt_in=True) is None


def test_native_ep2_is_independent_of_megamoe_admission():
    cfg = config(2, hy4_pcp2_ht_trial=True, hyv4_flash_engram_ep2=True,
                 hy4_flash_megamoe=False)
    cfg.kernel_config = NS(moe_backend='deep_gemm')
    cfg.cache_config = NS(cache_dtype='fp8_ds_mla')
    cfg.attention_config = NS(hisparse_config=None)
    cfg.speculative_config = None
    cfg.use_v2_model_runner = True
    flags = {'HCU_HY4_FLASH_NATIVE_EP2_INDEXPOOL':'1','HCU_FLASH_PCP2_TRIAL':'1'}
    with patch.dict(os.environ, {}, clear=True):
        assert module.native_ep2_producer(cfg) is False
        assert module.dynamic_indexpool_topology(cfg) is None
    with patch.dict(os.environ, flags, clear=True):
        assert module.native_ep2_producer(cfg) is True
        assert module.dynamic_indexpool_topology(cfg) == 'pcp2'
        assert module.small_producer(cfg) is False
        for key in ('hy4_pcp2_ht_trial','hyv4_flash_engram_ep2','hyv4_flash_dynamic_indexpool'):
            cfg.additional_config[key]=False
            assert module.native_ep2_producer(cfg) is False
            cfg.additional_config[key]=True
        for key in ('hy4_flash_megamoe','hyv4_flash_engram_ep4',
                    'hyv4_flash_engram_cpu_offload','hyv4_flash_engram_shared'):
            cfg.additional_config[key]=True
            assert module.native_ep2_producer(cfg) is False
            cfg.additional_config.pop(key)
        cfg.kernel_config.moe_backend='deep_gemm_mega_moe'
        assert module.native_ep2_producer(cfg) is False
        cfg.kernel_config.moe_backend='deep_gemm'
        cfg.parallel_config.tensor_parallel_size=2
        assert module.native_ep2_producer(cfg) is False
        cfg.parallel_config.tensor_parallel_size=1
        cfg.kv_transfer_config.kv_role='kv_consumer'
        assert module.native_ep2_producer(cfg) is False


if __name__ == "__main__":
    test_p16_unchanged()
    test_p8_requires_all_gates()
    test_ep8_environment_opt_in()
    test_common_rejections()
    test_native_ep2_is_independent_of_megamoe_admission()
    print("INDEXPOOL_DYNAMIC_GATE_CPU_PASS")
