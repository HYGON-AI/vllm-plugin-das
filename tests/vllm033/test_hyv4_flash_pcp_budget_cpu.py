# SPDX-License-Identifier: Apache-2.0
"""Exercise the Flash producer's scheduler admission without importing GPU providers."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from hcu_vllm_das.dsv41.profile_worker import local_token_bound
from hcu_vllm_das.models.hy_v4_flash import ht_prefill_graph as graph
from test_hyv4_flash_pcp_runtime import configuration


def producer(tokens, *, pcp=16, mega=True, large=True):
    opts = dict(pcp=True, pcp_ep_ht=True, supernode16=pcp == 16,
                megamoe=mega, pcp_large_budget=large)
    flags = {name: '1' for name in graph._FLAGS}
    flags.update({'HCU_HY4_FLASH_EXPERIMENTAL_' + key.upper(): '1'
                  for key, value in opts.items() if value})
    cfg = configuration(tp=1, pcp=pcp)
    cfg.additional_config = {'hy4_flash_' + key: value for key, value in opts.items()}
    cfg.scheduler_config = NS(max_num_seqs=1024 if pcp == 16 else 16,
                              max_num_batched_tokens=tokens, max_num_scheduled_tokens=tokens)
    cfg.parallel_config.enable_expert_parallel = True
    cfg.parallel_config.all2all_backend = 'deepep_high_throughput'
    cfg.model_config.hf_text_config.flash_deepep_ht = True
    cfg.kernel_config.moe_backend = 'deep_gemm_mega_moe' if mega else 'deep_gemm'
    cfg.kv_transfer_config = NS(kv_connector='MooncakeConnector', kv_role='kv_producer',
                                kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake')
    cfg.compilation_config.cudagraph_mode.name = 'PIECEWISE'
    cfg.compilation_config.use_inductor_graph_partition = False
    cfg.compilation_config.pass_config = NS(fuse_attn_quant=False)
    cfg.compilation_config.splitting_ops = ['vllm::moe_forward', 'vllm::moe_forward_shared']
    return cfg, flags


class FlashPrefillBudget(unittest.TestCase):
    def test_pcp4_64k_budget_keeps_dual_chunk_padding_within16384(self):
        cfg, flags = producer(65408, pcp=4)
        cfg.additional_config.update(hyv4_flash_engram_ep4=True,
                                     hyv4_flash_dynamic_indexpool=True)
        cfg.scheduler_config.async_scheduling = False
        cfg.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32, 64]
        flags.update(HCU_HY4_FLASH_EXPERIMENTAL_EP4='1',HCU_HY4_FLASH_PCP4_64K_BUDGET='1')
        self.assertEqual(local_token_bound(65408,16,4),16384)
        self.assertGreater(local_token_bound(65536,16,4),16384)
        for lengths in ([65408],[1]*15+[65393],[4088]*16):
            self.assertEqual(sum(lengths),65408)
            self.assertLessEqual(sum(2*((n+7)//8) for n in lengths),16384)
        with patch.dict(os.environ,flags,clear=True):
            graph.validate_config(cfg,require_splitting=True)
            for obj,field,value in (
                (cfg.scheduler_config,'max_num_batched_tokens',65536),
                (cfg.scheduler_config,'max_num_scheduled_tokens',65536),
                (cfg.scheduler_config,'max_num_seqs',17),
                (cfg.scheduler_config,'async_scheduling',True),
                (cfg.parallel_config,'prefill_context_parallel_size',8),
            ):
                with self.subTest(field=field),patch.object(obj,field,value):
                    with self.assertRaises(ValueError):graph.validate_config(cfg)
            with patch.dict(os.environ,{'HCU_HY4_FLASH_PCP4_MAX_LOCAL_BUDGET':'1'}):
                with self.assertRaises(ValueError):graph.validate_config(cfg)
            del os.environ['HCU_HY4_FLASH_PCP4_64K_BUDGET']
            with self.assertRaises(ValueError):graph.validate_config(cfg)

    def test_pcp4_maximum_budget_preserves_the_native_workspace_ceiling(self):
        cfg, flags = producer(40832, pcp=4)
        cfg.additional_config.update(hyv4_flash_engram_ep4=True,
                                     hyv4_flash_dynamic_indexpool=True)
        cfg.scheduler_config.async_scheduling = False
        cfg.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32, 64]
        flags.update(HCU_HY4_FLASH_EXPERIMENTAL_EP4='1',
                     HCU_HY4_FLASH_PCP4_MAX_LOCAL_BUDGET='1')
        self.assertEqual(local_token_bound(40832, 16, 4), 10240)
        self.assertGreater(local_token_bound(40960, 16, 4), 10240)
        for lengths in ([40832], [1] * 15 + [40817], [2552] * 16):
            self.assertEqual(sum(lengths), 40832)
            self.assertLessEqual(sum(2 * ((n + 7) // 8) for n in lengths), 10240)
        with patch.dict(os.environ, flags, clear=True):
            graph.validate_config(cfg, require_splitting=True)
            for obj, field, value in (
                (cfg.scheduler_config, 'max_num_seqs', 17),
                (cfg.scheduler_config, 'max_num_batched_tokens', 40960),
                (cfg.scheduler_config, 'max_num_scheduled_tokens', 40960),
                (cfg.scheduler_config, 'async_scheduling', True),
                (cfg.parallel_config, 'prefill_context_parallel_size', 8),
                (cfg.kernel_config, 'moe_backend', 'deep_gemm'),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    with self.assertRaises(ValueError):graph.validate_config(cfg)
            del os.environ['HCU_HY4_FLASH_PCP4_MAX_LOCAL_BUDGET']
            with self.assertRaises(ValueError):graph.validate_config(cfg)

    def test_limits_for_both_scheduler_fields(self):
        for pcp, mega, large, limit in (
            (16, True, True, 40960), (16, False, True, 32768),
            (8, True, True, 32768), (8, False, True, 32768),
            (16, True, False, 8192), (8, False, False, 8192),
        ):
            cfg, flags = producer(limit, pcp=pcp, mega=mega, large=large)
            with self.subTest(pcp=pcp, mega=mega, large=large), patch.dict(os.environ, flags, clear=True):
                graph.validate_config(cfg, require_splitting=True)
                for field in ('max_num_batched_tokens', 'max_num_scheduled_tokens'):
                    with patch.object(cfg.scheduler_config, field, limit + 1), self.assertRaises(ValueError):
                        graph.validate_config(cfg)

    def test_explicit_opt_ins_and_producer_geometry(self):
        cfg, flags = producer(40960)
        for name in flags:
            with self.subTest(flag=name), patch.dict(os.environ, flags, clear=True):
                del os.environ[name]
                with self.assertRaises(ValueError):
                    graph.validate_config(cfg)
        with patch.dict(os.environ, flags, clear=True):
            for key in cfg.additional_config:
                with self.subTest(key=key), patch.dict(cfg.additional_config, {key: False}):
                    with self.assertRaises(ValueError):
                        graph.validate_config(cfg)
            for obj, field, value in (
                (cfg.parallel_config, 'enable_expert_parallel', False),
                (cfg.parallel_config, 'prefill_context_parallel_size', 8),
                (cfg.parallel_config, 'data_parallel_size', 2),
                (cfg.kernel_config, 'moe_backend', 'deep_gemm'),
                (cfg.kv_transfer_config, 'kv_role', 'kv_consumer'),
                (cfg.scheduler_config, 'max_num_seqs', 1025),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    with self.assertRaises(ValueError):
                        graph.validate_config(cfg)

    def test_pcp16_dual_chunk_padding_fits_aligned_workspace(self):
        for tokens, expected in ((32768, 4096), (40960, 4608)):
            capacity = local_token_bound(tokens, 1024, 16)
            self.assertEqual(capacity, expected)
            self.assertEqual(capacity % 64, 0)
            # A rank owns two mirrored chunks per request, including partial tails.
            for lengths in ([tokens], [1] * 1023 + [tokens - 1023], [tokens // 1024] * 1024):
                self.assertEqual(sum(lengths), tokens)
                self.assertLessEqual(sum(2 * ((n + 31) // 32) for n in lengths), capacity)


if __name__ == '__main__':
    unittest.main()
