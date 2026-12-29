"""The private SWA kernel must not admit other roles or attention modes."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from hcu_vllm_das.models.hy_v4_flash.swa_resident512 import requested,configure,FLAG


def config():
    return NS(parallel_config=NS(tensor_parallel_size=1,prefill_context_parallel_size=4,
        data_parallel_size=1,pipeline_parallel_size=1,decode_context_parallel_size=1,
        enable_expert_parallel=True),kernel_config=NS(moe_backend='deep_gemm_mega_moe'),
        kv_transfer_config=NS(kv_role='kv_producer'),cache_config=NS(cache_dtype='fp8_ds_mla'),
        attention_config=NS(hisparse_config=None),speculative_config=None,
        compilation_config=NS(cudagraph_mode=NS(name='PIECEWISE')))


class PrivateSwaPolicy(unittest.TestCase):
    def test_default_never_loads_a_library_or_queries_a_device(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(requested(config()))
            self.assertIsNone(configure(config(),None,64))

    def test_explicit_scope_and_dsa_nonselection(self):
        flags={FLAG:'1','HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL':'1',
               'HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE':'all'}
        cfg=config()
        with patch.dict(os.environ,flags,clear=True):
            self.assertTrue(requested(cfg))
            self.assertIsNone(configure(cfg,None,32))
            with self.assertRaises(ValueError):configure(cfg,None,64)
            for obj,key,value in [
                (cfg.parallel_config,'prefill_context_parallel_size',8),
                (cfg.parallel_config,'decode_context_parallel_size',2),
                (cfg.parallel_config,'data_parallel_size',2),
                (cfg.kernel_config,'moe_backend','deep_gemm'),
                (cfg.kv_transfer_config,'kv_role','kv_consumer'),
                (cfg.attention_config,'hisparse_config',NS()),
                (cfg,'speculative_config',NS()),
                (cfg.compilation_config.cudagraph_mode,'name','FULL'),
            ]:
                with self.subTest(field=key),patch.object(obj,key,value):
                    with self.assertRaises(ValueError):requested(cfg)
            os.environ['HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE']='dsa'
            with self.assertRaises(ValueError):requested(cfg)

    def test_invalid_switch_fails_closed(self):
        with patch.dict(os.environ,{FLAG:'yes'},clear=True):
            with self.assertRaises(ValueError):requested(config())
