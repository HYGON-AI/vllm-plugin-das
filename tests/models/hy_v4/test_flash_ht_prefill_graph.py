"""HT producer admission must compose with native PD and MoE graph splits."""

from copy import deepcopy
import gc
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


DIRECTORY = Path(__file__).resolve().parent
SOURCE = DIRECTORY.parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'
PACKAGE = '_flash_ht_prefill_graph_test'
namespace = ModuleType(PACKAGE)
namespace.__path__ = [str(SOURCE)]
sys.modules[PACKAGE] = namespace


def load(name):
    spec = importlib.util.spec_from_file_location(PACKAGE + '.' + name, SOURCE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GRAPH, PD = load('ht_prefill_graph'), load('pd_runtime')
spec = importlib.util.spec_from_file_location('ht_prefill_fixture',
    DIRECTORY / 'test_flash_parallel_pd_experimental.py')
FIXTURE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FIXTURE)
FLAGS = {name: '1' for name in GRAPH._FLAGS}


class Compilation(NS):
    pass


def configuration(dp=4):
    cfg = FIXTURE.configuration('ht', 2, 1, dp)
    cfg.model_config.enforce_eager = False
    cfg.cache_config.enable_prefix_caching = True
    cfg.parallel_config.eplb_config = NS(num_redundant_experts=0)
    cfg.scheduler_config = NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=8192)
    cfg.compilation_config = Compilation(mode=NS(name='VLLM_COMPILE'),
        cudagraph_mode=NS(name='PIECEWISE'), cudagraph_mm_encoder=False,
        splitting_ops=None, use_inductor_graph_partition=False,
        pass_config=NS(fuse_attn_quant=False, enable_sp=False))
    return cfg


class HTPrefillGraph(unittest.TestCase):
    def setUp(self):
        context = patch.dict(os.environ, FLAGS, clear=True)
        context.start()
        self.addCleanup(context.stop)

    def test_all_dp_ranks_retain_native_pd_and_require_dynamic_moe_splits(self):
        for dp in (2, 4):
            for rank in range(dp):
                cfg = configuration(dp)
                cfg.parallel_config.data_parallel_rank = rank
                before = deepcopy(cfg)
                GRAPH.validate_config(cfg)
                self.assertEqual(cfg, before)
                with self.assertRaises(ValueError):
                    PD.parallel_pd_enabled(cfg)
                cfg.compilation_config.splitting_ops = ['vllm::unified_attention', *GRAPH._MOE_OPS]
                self.assertTrue(PD.parallel_pd_enabled(cfg))

    def test_each_opt_in_and_capture_boundary_is_required(self):
        for missing in FLAGS:
            with self.subTest(missing=missing), patch.dict(os.environ,
                    {key: value for key, value in FLAGS.items() if key != missing}, clear=True):
                with self.assertRaises(ValueError):
                    GRAPH.validate_config(configuration())
        for missing in GRAPH._MOE_OPS:
            cfg = configuration()
            cfg.compilation_config.splitting_ops = [op for op in GRAPH._MOE_OPS if op != missing]
            with self.assertRaises(ValueError):
                GRAPH.validate_config(cfg, require_splitting=True)

    def test_no_consumer_full_graph_draft_or_other_parallel_mode_is_admitted(self):
        mutations = (
            ('kv_transfer_config', 'kv_role', 'kv_consumer'),
            ('kv_transfer_config', 'kv_connector', 'NixlConnector'),
            ('kv_transfer_config', 'kv_connector_module_path', 'custom.connector'),
            ('parallel_config', 'tensor_parallel_size', 1),
            ('parallel_config', 'data_parallel_size', 8),
            ('parallel_config', 'data_parallel_size_local', 1),
            ('parallel_config', 'data_parallel_rank', 4),
            ('parallel_config', 'pipeline_parallel_size', 2),
            ('parallel_config', 'prefill_context_parallel_size', 8),
            ('parallel_config', 'decode_context_parallel_size', 2),
            ('parallel_config', 'enable_expert_parallel', False),
            ('parallel_config', 'all2all_backend', 'deepep_low_latency'),
            ('parallel_config', 'use_sequence_parallel_moe', True),
            ('parallel_config', 'enable_dbo', True),
            ('parallel_config', 'enable_eplb', True),
            ('model_config', 'enforce_eager', True),
            ('model_config', 'quantization', 'fp8'),
            ('model_config', 'multimodal_config', NS(language_model_only=False)),
            ('kernel_config', 'moe_backend', 'aiter'),
            ('cache_config', 'enable_prefix_caching', False),
            ('cache_config', 'cache_dtype', 'auto'),
            ('attention_config', 'hisparse_config', NS()),
            ('scheduler_config', 'max_num_scheduled_tokens', 8193),
            ('scheduler_config', 'max_num_batched_tokens', True),
            ('compilation_config', 'mode', NS(name='NONE')),
            ('compilation_config', 'cudagraph_mode', NS(name='FULL_AND_PIECEWISE')),
            ('compilation_config', 'use_inductor_graph_partition', True),
            ('compilation_config', 'splitting_ops', []),
            (None, 'additional_config', {'hy4_flash_tp_dp': True}),
            (None, 'speculative_config', NS(method='dfly')),
            (None, 'lora_config', NS()),
        )
        for section, field, value in mutations:
            with self.subTest(section=section, field=field):
                cfg = configuration()
                setattr(getattr(cfg, section) if section else cfg, field, value)
                with self.assertRaises(ValueError):
                    GRAPH.validate_config(cfg)
        with self.assertRaises(ValueError):
            GRAPH.validate_config(configuration(), breakable=True)
        with self.assertRaises(ValueError):
            GRAPH.bind_config(configuration(), deepep_auto=True)

    def test_process_binding_and_reviewed_core_abi_are_required(self):
        cfg = configuration()
        comp = cfg.compilation_config
        with self.assertRaises(RuntimeError):
            GRAPH.prepare_splitting(comp, 'deepep_high_throughput', 4, lambda: None)
        GRAPH.bind_config(cfg)
        with patch.object(GRAPH, '_check_split_abi') as abi:
            self.assertTrue(GRAPH.prepare_splitting(comp, 'deepep_high_throughput', 4, abi))
            abi.assert_called_once()
            with self.assertRaises(RuntimeError):
                GRAPH.prepare_splitting(comp, 'deepep_high_throughput', 2, abi)
            with patch.object(GRAPH.os, 'getpid', return_value=-1):
                with self.assertRaises(RuntimeError):
                    GRAPH.prepare_splitting(comp, 'deepep_high_throughput', 4, abi)
        with self.assertRaises(RuntimeError):
            GRAPH._check_split_abi(GRAPH.prepare_splitting)
        key = id(comp)
        del cfg, comp
        gc.collect()
        self.assertNotIn(key, GRAPH._bindings)

    def test_core_disable_is_restored_only_with_preserved_attention_splits(self):
        cfg = configuration()
        comp = cfg.compilation_config
        with self.assertRaises(RuntimeError):
            GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))
        comp.cudagraph_mode = NS(name='NONE')
        with self.assertRaises(RuntimeError):
            GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))
        comp.splitting_ops = ['vllm::unified_attention']
        GRAPH.finish_splitting(comp, NS(name='PIECEWISE'))
        self.assertEqual(comp.splitting_ops, ['vllm::unified_attention', *GRAPH._MOE_OPS])
        GRAPH.validate_config(cfg, require_splitting=True)
        self.assertTrue(PD.experimental_pd_enabled(cfg))

    def test_disabled_option_preserves_original_eager_ht_pd(self):
        cfg = configuration()
        cfg.model_config.enforce_eager = True
        with patch.dict(os.environ, {key: value for key, value in FLAGS.items() if key != GRAPH.FLAG}, clear=True):
            before = deepcopy(cfg)
            self.assertFalse(GRAPH.requested(cfg))
            self.assertFalse(GRAPH.bind_config(cfg))
            self.assertFalse(GRAPH.prepare_splitting(cfg.compilation_config,
                'deepep_high_throughput', 4, lambda: None))
            self.assertTrue(PD.experimental_pd_enabled(cfg))
            self.assertEqual(cfg, before)


if __name__ == '__main__':
    unittest.main()
