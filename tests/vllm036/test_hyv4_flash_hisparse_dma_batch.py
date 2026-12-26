# SPDX-License-Identifier: Apache-2.0
"""Portable descriptor/CPU-copy parity for the owned HiSparse DMA seam."""
import ctypes
import sys
import unittest
from enum import Enum
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

SOURCE = (Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das'
          / 'models/hy_v4_flash/hisparse_dma.py')


class ArrayTensor:
    def __init__(self, array):
        self.array = array
        self.pointer_queries = 0

    @property
    def shape(self):
        return self.array.shape

    def element_size(self):
        return self.array.dtype.itemsize

    def stride(self, axis):
        return self.array.strides[axis] // self.element_size()

    def data_ptr(self):
        self.pointer_queries += 1
        return self.array.ctypes.data


class Worker:
    def __init__(self, layers=8):
        self.kernel_block_size = 64
        self.is_host_writer = True
        self.native_calls = self.init_calls = 0
        self.records = []
        self.inputs = []
        for index in range(layers):
            width = (64, 80, 96, 128)[index % 4]
            backing = np.zeros((4, 68, width), dtype=np.uint8)
            source = backing[:, :64]
            source[:] = (index + np.arange(64)[None, :, None]) % 251
            self.inputs.append((ArrayTensor(source), ArrayTensor(np.full((256, width), 205, dtype=np.uint8))))
        self.cache_handles = [SimpleNamespace(runtime=SimpleNamespace(resident_source_index=i % 2))
                              for i in range(layers)]
        self._init_dma()
        self.set_mirrors(3)

    def _init_dma(self):
        self.init_calls += 1
        self.resident_caches = tuple(pair[0] for pair in self.inputs)
        self.host_caches = tuple(pair[1] for pair in self.inputs)

    def set_mirrors(self, count):
        self._row_mirrors = (object(),) * count
        self._row_mirror_num_rows = 2 * count
        self._row_mirror_source_starts = np.tile(np.array([[65, 130]], dtype=np.int64), (count, 1))
        self._row_mirror_destination_starts = np.full(count, 9, dtype=np.int64)
        self._row_mirror_counts = np.full(count, 2, dtype=np.int64)

    def _acquire_dma_descriptors(self, count):
        return SimpleNamespace(src_np=np.zeros(count, dtype=np.int64),
                               dst_np=np.zeros(count, dtype=np.int64),
                               sizes_np=np.zeros(count, dtype=np.int64))

    def expected(self, layers):
        triples = []
        for mirror in range(len(self._row_mirrors)):
            for index in layers:
                source, destination = self.inputs[index]
                source_index = self.cache_handles[index].runtime.resident_source_index
                slot = self._row_mirror_source_starts[mirror, source_index]
                block, offset = divmod(int(slot), 64)
                width = source.shape[-1] * source.element_size()
                triples.append((source.array.ctypes.data + block * source.array.strides[0] + offset * width,
                    destination.array.ctypes.data + int(self._row_mirror_destination_starts[mirror]) * width,
                    int(self._row_mirror_counts[mirror]) * width))
        return np.asarray(triples, dtype=np.int64)

    def _submit_dma_descriptors(self, descriptors, count, ready_event=None):
        values = np.stack((descriptors.src_np[:count], descriptors.dst_np[:count],
                           descriptors.sizes_np[:count]), axis=1).copy()
        self.records.append((values, ready_event))

    def _enqueue_row_dma(self, layers, ready_event=None):
        self.native_calls += 1
        if layers and self._row_mirror_num_rows and self.is_host_writer:
            self.records.append((self.expected(layers), ready_event))


class TestHiSparseDMABatching(unittest.TestCase):
    def provider(self):
        self.assertTrue(SOURCE.is_file(), 'owned batched DMA provider is missing')
        spec = spec_from_file_location('_hisparse_dma_under_test', SOURCE)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_exact_descriptor_order_ready_event_and_copied_bytes(self):
        provider = self.provider()
        worker = Worker()
        provider.install_row_dma_batching(worker)
        ready = object()
        layers = (0, 1, 2, 3)
        worker._enqueue_row_dma(layers, ready_event=ready)
        actual, event = worker.records[-1]
        np.testing.assert_array_equal(actual, worker.expected(layers))
        self.assertIs(event, ready)
        self.assertEqual(worker.native_calls, 0)
        for source, destination, count in actual:
            ctypes.memmove(int(destination), int(source), int(count))
        for index in layers:
            source, destination = worker.inputs[index]
            source_index = worker.cache_handles[index].runtime.resident_source_index
            block, offset = divmod((65, 130)[source_index], 64)
            np.testing.assert_array_equal(destination.array[9:11], source.array[block, offset:offset+2])
            self.assertTrue(np.all(destination.array[:9] == 205))
            self.assertTrue(np.all(destination.array[11:] == 205))

    def test_multiple_layer_groups_reuse_geometry_and_rebinding_refreshes(self):
        provider = self.provider()
        worker = Worker()
        provider.install_row_dma_batching(worker)
        for _ in range(3):
            worker._enqueue_row_dma((0, 1, 2, 3))
            worker._enqueue_row_dma((4, 5, 6, 7))
        self.assertEqual([x.pointer_queries for pair in worker.inputs for x in pair], [1] * 16)
        old = worker.inputs
        worker.inputs = Worker().inputs
        worker._init_dma()
        self.assertEqual(worker.init_calls, 2)
        worker._enqueue_row_dma((0, 1, 2, 3))
        np.testing.assert_array_equal(worker.records[-1][0], worker.expected((0, 1, 2, 3)))
        self.assertNotEqual(old[0][0].array.ctypes.data, worker.inputs[0][0].array.ctypes.data)

    def test_native_fallback_limits_and_nonwriter(self):
        provider = self.provider()
        worker = Worker()
        provider.install_row_dma_batching(worker)
        worker._enqueue_row_dma((0, 1, 2))
        worker.set_mirrors(1025)
        worker._enqueue_row_dma((0, 1, 2, 3))
        worker.is_host_writer = False
        worker._enqueue_row_dma((0, 1, 2, 3))
        self.assertEqual(worker.native_calls, 3)
        self.assertEqual(len(worker.records), 2)

    def test_invalid_source_destination_and_process_are_rejected(self):
        provider = self.provider()
        for field, value in (('_row_mirror_source_starts', np.array([[256, 130]] * 3)),
                             ('_row_mirror_destination_starts', np.full(3, 255))):
            worker = Worker()
            provider.install_row_dma_batching(worker)
            setattr(worker, field, value)
            with self.assertRaisesRegex(RuntimeError, 'out of range'):
                worker._enqueue_row_dma((0, 1, 2, 3))
        worker = Worker()
        provider.install_row_dma_batching(worker)
        with (patch.object(provider.os, 'getpid', return_value=-1),
              self.assertRaisesRegex(RuntimeError, 'process')):
            worker._enqueue_row_dma((0, 1, 2, 3))

    def test_connector_installs_only_on_worker_and_checks_before_forward(self):
        # Hardware-bound constructor and configuration validation are boundary
        # doubles; the connector subclass, provider and lifecycle hooks are real.
        package = ModuleType('_hisparse_connector_contract')
        package.__path__ = [str(SOURCE.parent)]
        config = ModuleType(package.__name__ + '.hisparse_config_compat')
        config.validate_hisparse_runtime = lambda _: None
        config.arm_hisparse_engine_handshake = lambda _: None

        class Role(Enum):
            SCHEDULER = 0
            WORKER = 1

        class NativeConnector:
            def __init__(self, vllm_config, role, kv_cache_config):
                self.connector_worker = Worker() if role is Role.WORKER else None
                self.forward_calls = []

            def start_load_kv(self, forward_context, **kwargs):
                self.forward_calls.append((forward_context, kwargs))

        modules = {package.__name__: package, config.__name__: config}
        with patch.dict(sys.modules, modules):
            spec = spec_from_file_location(package.__name__ + '.hisparse_planner_compat',
                                           SOURCE.with_name('hisparse_planner_compat.py'))
            planner = module_from_spec(spec)
            spec.loader.exec_module(planner)
            connector_type, _ = planner._make_types(
                SimpleNamespace(DefaultKVCacheConfigBuilder=object), None,
                SimpleNamespace(HiSparseConnector=NativeConnector, KVConnectorRole=Role))
            cfg = SimpleNamespace(attention_config=SimpleNamespace(
                hisparse_config=SimpleNamespace(eager_host_mirror=True)))
            scheduler = connector_type(cfg, Role.SCHEDULER, None)
            self.assertIsNone(scheduler.connector_worker)
            connector = connector_type(cfg, Role.WORKER, None)
            worker = connector.connector_worker
            self.assertTrue(hasattr(worker, '_hcu_row_dma_state'),
                            'HCU connector did not install its worker DMA provider')
            self.assertIs(type(worker)._enqueue_row_dma, Worker._enqueue_row_dma)
            context, rows = object(), object()
            connector.start_load_kv(context, num_tokens=6, request_state_indices=rows)
            self.assertEqual(connector.forward_calls, [(context, {
                'num_tokens': 6, 'request_state_indices': rows})])
            worker._enqueue_row_dma = worker._hcu_row_dma_state.original_enqueue
            with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
                connector.start_load_kv(context)
            self.assertEqual(len(connector.forward_calls), 1)


if __name__ == '__main__':
    unittest.main()
