"""HT cache collisions must miss even when shape and subgraph index match."""

import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/ht_graph_cache.py'
SPEC = importlib.util.spec_from_file_location('flash_ht_graph_cache_test', SOURCE)
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)
KEY = ((1, 8192), 0, 'inductor')


def manager_class():
    class Manager:
        def __init__(self):
            self.compilation_config = NS(mode=NS(name='VLLM_COMPILE'),
                cudagraph_mode=NS(name='PIECEWISE'), splitting_ops=list(CACHE._OPS))
            self.compiler = NS(name='inductor')
            self.cache, self.compilations = {}, 0
            self.is_cache_updated = False

        def load(self, graph, example_inputs, graph_index, compile_range):
            entry = self.cache.get((compile_range, graph_index, self.compiler.name))
            return None if entry is None else entry['graph_handle']

        def compile(self, graph, example_inputs, additional_inductor_config,
                    compilation_config, compile_range, graph_index=0,
                    num_graphs=1, is_encoder=False):
            result = self.load(graph, example_inputs, graph_index, compile_range)
            if result is not None:
                return result
            self.compilations += 1
            self.cache[(compile_range, graph_index, self.compiler.name)] = {
                'graph_handle': graph, 'cache_key': 'backend-key:' + graph}
            return graph

    return Manager


def compile_graph(manager, graph):
    return manager.compile(graph, [], {}, manager.compilation_config, KEY[0])


class HTGraphCache(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {CACHE._FLAG: '1'}, clear=True)
        self.env.start()
        self.hash = patch.object(CACHE, '_fingerprint', side_effect=lambda graph, inputs: graph)
        self.hash.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.hash.stop)

    def guarded(self):
        manager = manager_class()
        manager.load, manager.compile = CACHE._methods(manager.load, manager.compile)
        return manager()

    def test_graph_collision_is_reproduced_then_rejected(self):
        unsafe = manager_class()()
        self.assertEqual(compile_graph(unsafe, 'graph-a'), 'graph-a')
        self.assertEqual(compile_graph(unsafe, 'graph-b'), 'graph-a')
        guarded = self.guarded()
        for graph in ('graph-a', 'graph-b', 'graph-a'):
            self.assertEqual(compile_graph(guarded, graph), graph)
        self.assertEqual(guarded.compilations, 3)

    def test_matching_graph_reuses_its_artifact(self):
        manager = self.guarded()
        for _ in range(3):
            self.assertEqual(compile_graph(manager, 'graph-a'), 'graph-a')
        self.assertEqual(manager.compilations, 1)
        self.assertEqual(manager.cache[KEY][CACHE._FIELD], 'graph-a')

    def test_legacy_cache_entry_misses(self):
        manager = self.guarded()
        manager.cache[KEY] = {'graph_handle': 'wrong-legacy-graph'}
        self.assertEqual(compile_graph(manager, 'graph-a'), 'graph-a')
        self.assertEqual(manager.compilations, 1)

    def test_unhashable_graph_cannot_read_or_publish_a_fingerprint(self):
        manager = self.guarded()
        compile_graph(manager, 'graph-a')
        with patch.object(CACHE, '_fingerprint', return_value=None):
            for _ in range(2):
                self.assertEqual(compile_graph(manager, 'graph-b'), 'graph-b')
        self.assertNotIn(CACHE._FIELD, manager.cache[KEY])
        self.assertEqual(manager.compilations, 3)

    def test_each_capture_boundary_and_opt_in_is_required(self):
        manager = self.guarded()
        self.assertTrue(CACHE._active(manager))
        for missing in CACHE._OPS:
            manager.compilation_config.splitting_ops = list(CACHE._OPS - {missing})
            self.assertFalse(CACHE._active(manager))
        manager.compilation_config.splitting_ops = list(CACHE._OPS)
        for mode in ('NONE', 'FULL', 'FULL_AND_PIECEWISE'):
            manager.compilation_config.cudagraph_mode.name = mode
            self.assertFalse(CACHE._active(manager))
        manager.compilation_config.cudagraph_mode.name = 'PIECEWISE'
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(CACHE._active(manager))
            self.hash.stop()
            self.assertEqual(compile_graph(manager, 'graph-a'), 'graph-a')
            self.assertNotIn(CACHE._FIELD, manager.cache[KEY])

    def test_restart_preserves_fingerprint_and_rejects_other_graph(self):
        first = self.guarded()
        compile_graph(first, 'graph-a')
        restored = self.guarded()
        restored.cache[KEY] = ast.literal_eval(repr(first.cache[KEY]))
        self.assertEqual(compile_graph(restored, 'graph-a'), 'graph-a')
        self.assertEqual(restored.compilations, 0)
        self.assertEqual(compile_graph(restored, 'graph-b'), 'graph-b')
        self.assertEqual(restored.compilations, 1)

    def test_compile_without_new_handle_does_not_relabel_old_artifact(self):
        manager = manager_class()

        def uncached_compile(self, graph, example_inputs, additional_inductor_config,
                compilation_config, compile_range, graph_index=0, num_graphs=1, is_encoder=False):
            return graph

        manager.load, manager.compile = CACHE._methods(manager.load, uncached_compile)
        instance = manager()
        instance.cache[KEY] = {'graph_handle': 'legacy-other-graph'}
        self.assertEqual(compile_graph(instance, 'graph-a'), 'graph-a')
        self.assertNotIn(CACHE._FIELD, instance.cache[KEY])
        self.assertIsNone(instance.load('graph-a', [], 0, KEY[0]))


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch CPU environment required')
class RealFingerprint(unittest.TestCase):
    def test_real_fx_graph_constants_shapes_strides_and_outputs(self):
        import torch

        self.assertFalse(torch.cuda.is_initialized())
        tensor = torch.zeros(4, 8)
        graphs = [torch.fx.symbolic_trace(function) for function in (
            lambda x: x + 1, lambda x: x + 2, lambda x: x * 1,
            lambda x: (x + 1, x))]
        fingerprints = [CACHE._fingerprint(graph, [tensor]) for graph in graphs]
        self.assertTrue(all(isinstance(value, str) and value for value in fingerprints))
        self.assertEqual(len(set(fingerprints)), len(graphs))
        self.assertEqual(fingerprints[0], CACHE._fingerprint(graphs[0], [tensor.clone()]))
        self.assertNotEqual(fingerprints[0], CACHE._fingerprint(graphs[0], [torch.zeros(8, 8)]))
        self.assertNotEqual(fingerprints[0], CACHE._fingerprint(graphs[0], [torch.zeros(8, 4).t()]))
        self.assertFalse(torch.cuda.is_initialized())


@unittest.skipUnless(importlib.util.find_spec('vllm'), 'installed Core033 required')
class InstalledCore(unittest.TestCase):
    def test_actual_reviewed_methods_install_without_initializing_gpu(self):
        import torch
        from vllm.compilation.backends import CompilerManager

        self.assertFalse(torch.cuda.is_initialized())
        with patch.dict(os.environ, {CACHE._FLAG: '1'}), \
                patch.object(CACHE, '_state', None), \
                patch.object(CompilerManager, 'load', CompilerManager.load), \
                patch.object(CompilerManager, 'compile', CompilerManager.compile):
            self.assertTrue(CACHE.install_compat())
            self.assertTrue(CACHE.check_health()['legacy_unfingerprinted_entries_rejected'])
            self.assertFalse(CACHE.install_compat())
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
