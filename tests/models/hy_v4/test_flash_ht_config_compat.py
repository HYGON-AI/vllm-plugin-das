"""Exercise the installed Core callbacks, without importing retired vllm_hcu."""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('ht_config_fixture',
    Path(__file__).with_name('test_flash_ht_prefill_graph.py'))
FIXTURE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FIXTURE)
COMPAT = FIXTURE.load('ht_config_compat')
FLAGS = {**FIXTURE.FLAGS, 'VLLM_USE_BREAKABLE_CUDAGRAPH': '0'}


@unittest.skipUnless(importlib.util.find_spec('vllm'), 'installed Core033 required')
class ActiveConfig(unittest.TestCase):
    def setUp(self):
        from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
        self.compilation_cls, self.config_cls = CompilationConfig, VllmConfig
        self.piecewise = CUDAGraphMode.PIECEWISE
        contexts = (
            patch.dict(os.environ, FLAGS),
            patch.object(COMPAT, '_state', None),
            patch.object(VllmConfig, '_maybe_enable_breakable_cudagraph',
                         VllmConfig._maybe_enable_breakable_cudagraph),
            patch.object(CompilationConfig, 'set_splitting_ops_for_v1',
                         CompilationConfig.set_splitting_ops_for_v1),
        )
        for context in contexts:
            context.start()
            self.addCleanup(context.stop)

    def configuration(self):
        from vllm.config.parallel import ParallelConfig
        config = FIXTURE.configuration()
        config.parallel_config = ParallelConfig(
            tensor_parallel_size=2, data_parallel_size=4, data_parallel_size_local=4,
            enable_expert_parallel=True, all2all_backend='deepep_high_throughput')
        config.parallel_config.set_dcp_defaults()
        config.compilation_config = self.compilation_cls(
            mode=3, cudagraph_mode='PIECEWISE', custom_ops=['none'])
        return config

    def test_installed_core_binds_and_keeps_attention_plus_moe_outside_graph(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        self.assertTrue(COMPAT.install_compat())
        config = self.configuration()
        # This Core hint is true for TP+DP+EP. The Flash expert constructor
        # explicitly keeps replicated rows; validate_moe still rejects sp_size>1.
        self.assertTrue(config.parallel_config.use_sequence_parallel_moe)
        self.assertFalse(self.config_cls._maybe_enable_breakable_cudagraph(config))
        config.compilation_config.set_splitting_ops_for_v1('deepep_high_throughput', 4)
        self.assertIs(config.compilation_config.cudagraph_mode, self.piecewise)
        self.assertTrue(config.compilation_config.splitting_ops_contain_attention())
        FIXTURE.GRAPH.validate_config(config, require_splitting=True)
        self.assertFalse(COMPAT.install_compat())
        self.assertTrue(COMPAT.check_health()['active_adapter_path'])
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(any(name == 'vllm_hcu' or name.startswith('vllm_hcu.')
                             for name in sys.modules))

    def test_unbound_and_other_topology_cannot_restore_capture(self):
        COMPAT.install_compat()
        config = self.configuration()
        with self.assertRaisesRegex(RuntimeError, 'process-local config binding'):
            config.compilation_config.set_splitting_ops_for_v1('deepep_high_throughput', 4)
        config.parallel_config.tensor_parallel_size = 1
        with self.assertRaises(ValueError):
            self.config_cls._maybe_enable_breakable_cudagraph(config)

    def test_default_off_does_not_replace_callbacks(self):
        decision = self.config_cls._maybe_enable_breakable_cudagraph
        splitting = self.compilation_cls.set_splitting_ops_for_v1
        with patch.dict(os.environ, {FIXTURE.GRAPH.FLAG: '0'}):
            self.assertFalse(COMPAT.install_compat())
        self.assertIs(self.config_cls._maybe_enable_breakable_cudagraph, decision)
        self.assertIs(self.compilation_cls.set_splitting_ops_for_v1, splitting)

    def test_foreign_owner_and_post_install_drift_are_rejected(self):
        splitting = self.compilation_cls.set_splitting_ops_for_v1
        with patch.object(self.config_cls, '_maybe_enable_breakable_cudagraph', lambda self: False):
            with self.assertRaises(RuntimeError):
                COMPAT.install_compat()
        self.assertIs(self.compilation_cls.set_splitting_ops_for_v1, splitting)
        COMPAT.install_compat()
        with patch.object(self.compilation_cls, 'set_splitting_ops_for_v1', splitting):
            with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
                COMPAT.check_health()
        with patch.dict(os.environ, {FIXTURE.GRAPH.FLAG: '0'}):
            with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
                COMPAT.check_health()


if __name__ == '__main__':
    unittest.main()
