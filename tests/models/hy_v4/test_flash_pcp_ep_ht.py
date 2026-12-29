"""PCP/HT composition must retain token ownership, producer layout and graph splits."""

from copy import deepcopy
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_flash_ht_prefill_graph import GRAPH, PD, configuration as ht_configuration, load


PCP, COMBINED, HT = load('pcp_runtime'), load('pcp_ep_ht_runtime'), load('deepep_ht_runtime')


def configuration():
    cfg = ht_configuration()
    p = cfg.parallel_config
    p.tensor_parallel_size = p.data_parallel_size = p.data_parallel_size_local = 1
    p.prefill_context_parallel_size = 8
    p.enable_expert_parallel = True
    p.all2all_backend = 'deepep_high_throughput'
    hf = cfg.model_config.hf_text_config
    hf.hidden_size, hf.routed_expert_hidden_size = 3072, 1536
    hf.moe_intermediate_size, hf.n_routed_experts, hf.num_experts_per_tok = 1536, 512, 16
    cfg.model_config.dtype = 'torch.bfloat16'
    cfg.model_config.enable_prompt_embeds = False
    cfg.kv_transfer_config.kv_connector_module_path = 'hcu_vllm_das.hy4_pcp_mooncake'
    cfg.compilation_config.splitting_ops = ['vllm::unified_attention', *GRAPH._MOE_OPS]
    cfg.offload_config = None
    return cfg


class PCPHTComposition(unittest.TestCase):
    def test_pcp_and_pd_policies_share_one_eight_card_ht_configuration(self):
        cfg = configuration()
        before = deepcopy(cfg)
        self.assertTrue(PCP.enabled(cfg))
        self.assertTrue(PD.parallel_pd_enabled(cfg))
        self.assertTrue(PD.experimental_pd_enabled(cfg))
        GRAPH.validate_config(cfg, require_splitting=True)
        self.assertTrue(GRAPH.bind_config(cfg))
        with patch.object(GRAPH, '_check_split_abi'):
            self.assertTrue(GRAPH.prepare_splitting(cfg.compilation_config,
                'deepep_high_throughput', 1, lambda: None))
        self.assertEqual(cfg, before)

    def test_producer_accepts_core_default_without_overwriting_the_scheduler(self):
        for scheduled in (None, 4096, 8192):
            with self.subTest(scheduled=scheduled):
                cfg = configuration()
                cfg.scheduler_config.max_num_scheduled_tokens = scheduled
                before = deepcopy(cfg.scheduler_config)
                GRAPH.validate_config(cfg, require_splitting=True)
                self.assertTrue(PD.parallel_pd_enabled(cfg))
                self.assertEqual(cfg.scheduler_config, before)

    def test_official_parallel_flags_select_the_combined_path(self):
        cfg = configuration()
        self.assertTrue(PCP.requested(cfg) and COMBINED.requested(cfg))
        cfg.parallel_config.enable_expert_parallel = False
        self.assertFalse(COMBINED.requested(cfg))
        with self.assertRaises(ValueError):
            COMBINED.validate_config(cfg, require_splitting=True)

    def test_dp1_keeps_core_piecewise_and_still_splits_dynamic_moe(self):
        cfg = configuration()
        comp = cfg.compilation_config
        comp.splitting_ops = ['vllm::unified_attention']
        with self.assertRaises(RuntimeError):
            GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))
        GRAPH.bind_config(cfg)
        GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))
        self.assertEqual(comp.splitting_ops, ['vllm::unified_attention', *GRAPH._MOE_OPS])
        GRAPH.validate_config(cfg, require_splitting=True)
        comp.cudagraph_mode = NS(name='NONE')
        with self.assertRaises(RuntimeError):
            GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))

    def test_pcp_can_share_the_world_with_tp(self):
        for tp, pcp in ((1, 4), (2, 2), (2, 4)):
            with self.subTest(tp=tp, pcp=pcp):
                cfg = configuration()
                cfg.parallel_config.tensor_parallel_size = tp
                cfg.parallel_config.prefill_context_parallel_size = pcp
                self.assertTrue(PCP.enabled(cfg))
                self.assertTrue(PD.experimental_pd_enabled(cfg))
                GRAPH.validate_config(cfg, require_splitting=True)

    def test_token_topology_backend_and_kv_layout_cannot_be_substituted(self):
        mutations = (
            ('parallel_config', 'tensor_parallel_size', 3),
            ('parallel_config', 'prefill_context_parallel_size', 3),
            ('parallel_config', 'data_parallel_size', 8),
            ('parallel_config', 'data_parallel_size_local', 8),
            ('parallel_config', 'data_parallel_rank', True),
            ('parallel_config', 'pipeline_parallel_size', 2),
            ('parallel_config', 'decode_context_parallel_size', 2),
            ('parallel_config', 'enable_expert_parallel', False),
            ('parallel_config', 'all2all_backend', 'deepep_low_latency'),
            ('model_config', 'dtype', 'torch.float16'),
            ('model_config', 'enable_prompt_embeds', True),
            ('model_config', 'enforce_eager', True),
            ('kernel_config', 'moe_backend', 'aiter'),
            ('kv_transfer_config', 'kv_connector_module_path', None),
            ('kv_transfer_config', 'kv_role', 'kv_consumer'),
            ('compilation_config', 'cudagraph_mode', NS(name='FULL')),
            ('compilation_config', 'splitting_ops', ['vllm::unified_attention']),
        )
        for section, field, value in mutations:
            cfg = configuration()
            setattr(getattr(cfg, section), field, value)
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                COMBINED.validate_config(cfg, require_splitting=True)
        cfg = configuration()
        cfg.model_config.hf_text_config.routed_expert_hidden_size = 3072
        with self.assertRaises(ValueError):
            COMBINED.validate_config(cfg)

    def test_both_dynamic_moe_boundaries_are_required(self):
        for name in GRAPH._MOE_OPS:
            cfg = configuration()
            cfg.compilation_config.splitting_ops.remove(name)
            with self.subTest(name=name), self.assertRaises(ValueError):
                PD.parallel_pd_enabled(cfg)

    def test_published_checkpoint_does_not_need_hf_ht_flag(self):
        cfg = configuration()
        if hasattr(cfg.model_config.hf_text_config, 'flash_deepep_ht'):
            del cfg.model_config.hf_text_config.flash_deepep_ht
        self.assertFalse(getattr(cfg.model_config.hf_text_config, 'flash_deepep_ht', False))
        COMBINED.validate_config(cfg, require_splitting=True)
        GRAPH.validate_config(cfg, require_splitting=True)
        self.assertTrue(PD.parallel_pd_enabled(cfg))
        self.assertTrue(HT.requested(cfg))


if __name__ == '__main__':
    unittest.main()
