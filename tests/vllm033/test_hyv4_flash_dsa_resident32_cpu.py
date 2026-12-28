"""CPU-only scope admission for the private H32 DSA kernel."""
import copy
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

SOURCE=Path(os.environ.get('HY4_DSA_ADAPTER_SOURCE',str(
    Path(__file__).resolve().parents[2]/'adapter_extension/src/'
    'hcu_vllm_das/models/hy_v4_flash/dsa_resident32.py')))
spec=importlib.util.spec_from_file_location('dsa_resident32',SOURCE)
runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)

FLAGS={runtime.FLAG:'1','HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL':'1',
    'HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE':'all',
    'HCU_HY4_FLASH_EXPERIMENTAL_DSA_RESIDENT_PREFILL':'1'}


def config():
    return NS(parallel_config=NS(tensor_parallel_size=1,prefill_context_parallel_size=4,
        data_parallel_size=1,pipeline_parallel_size=1,decode_context_parallel_size=1,
        enable_expert_parallel=True),kernel_config=NS(moe_backend='deep_gemm_mega_moe'),
        kv_transfer_config=NS(kv_role='kv_producer'),cache_config=NS(cache_dtype='fp8_ds_mla'),
        attention_config=NS(hisparse_config=None),speculative_config=None,
        compilation_config=NS(cudagraph_mode=NS(name='PIECEWISE')))


class Admission(unittest.TestCase):
    def test_default_off_and_explicit_supported_scope(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(runtime.requested(config()))
        with patch.dict(os.environ,FLAGS,clear=True):
            self.assertTrue(runtime.requested(config()))
            self.assertIsNone(runtime.configure(config(),None,64))
            with self.assertRaises(ValueError):runtime.configure(config(),None,32)

    def test_unqualified_compositions_rejected(self):
        trials=[('parallel_config','prefill_context_parallel_size',8),
            ('parallel_config','data_parallel_size',4),
            ('parallel_config','decode_context_parallel_size',2),
            ('parallel_config','tensor_parallel_size',2),
            ('parallel_config','enable_expert_parallel',False),
            ('cache_config','cache_dtype','bfloat16'),
            ('kernel_config','moe_backend','deep_gemm'),
            ('attention_config','hisparse_config',NS())]
        with patch.dict(os.environ,FLAGS,clear=True):
            for section,key,value in trials:
                cfg=copy.deepcopy(config());setattr(getattr(cfg,section),key,value)
                with self.subTest(section=section,key=key):
                    with self.assertRaises(ValueError):runtime.requested(cfg)
            cfg=config();cfg.speculative_config=NS(method='dfly')
            with self.assertRaises(ValueError):runtime.requested(cfg)

    def test_precision_and_disable_flags_are_preserved(self):
        for flag,value in [(runtime.FLAG,'true'),
            ('HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE','swa'),
            ('FLASH_MLA_DSA_FP8_QK','1'),('FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL','0'),
            ('FLASH_MLA_DISABLE_DSA_MLS_PREFILL','0')]:
            with self.subTest(flag=flag),patch.dict(os.environ,{**FLAGS,flag:value},clear=True):
                with self.assertRaises(ValueError):runtime.requested(config())
        with self.assertRaises(ValueError):runtime.Resident32('relative.so','',None)


if __name__=='__main__':unittest.main()
