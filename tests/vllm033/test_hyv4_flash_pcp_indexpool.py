# SPDX-License-Identifier: Apache-2.0
"""CPU checks for PCP collective counts, input identity and cache lifetime."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np


class Tensor(np.ndarray):
    device = "cuda:0"

    def record_stream(self, stream):
        self.consumer = stream

    def data_ptr(self):
        return self.ctypes.data

    def stride(self):
        return self.strides

    def movedim(self, src, dst):
        return np.moveaxis(self, src, dst)


class TestPCPIndexPool(unittest.TestCase):
    def setUp(self):
        self.stream = NS(cuda_stream=1)
        self.cuda = NS(current_stream=lambda device: self.stream)
        self.gather = Mock(side_effect=lambda x, mapping: x[mapping.order])
        self.prepare = Mock(side_effect=lambda *args: tuple(object() for _ in range(4)))
        path = Path(__file__).parents[2] / (
            "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_indexpool.py"
        )
        spec = importlib.util.spec_from_file_location("_test.pcp_indexpool", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "torch": NS(cuda=self.cuda),
            "vllm.config": NS(CUDAGraphMode=NS(FULL="full")),
            "_test.indexpool_prepare": NS(prepare_query_metadata=self.prepare),
            "_test.pcp_global_write": NS(pcp_causal_gather=self.gather),
        }):
            spec.loader.exec_module(module)
        self.run_layer = module.prepare_pcp_inputs
        self.context = NS(additional_kwargs={}, cudagraph_runtime_mode="piecewise")
        self.meta = NS(
            pcp=NS(order=[2, 0, 1]), num_actual_tokens=3,
            query_start_loc=np.array([0, 1, 3]).view(Tensor),
            seq_lens=np.array([100, 33]).view(Tensor),
        )
        self.positions = np.arange(18).reshape(3, 6)[:, ::2].view(Tensor)
        self.keys = np.arange(12).reshape(3, 4).view(Tensor)

    def test_only_position_and_query_metadata_shared(self):
        for i in range(12):
            keys = self.keys + i
            k, p, q = self.run_layer(self.context, self.meta, keys, self.positions[:], 4)
            np.testing.assert_array_equal(k, keys[self.meta.pcp.order])
            np.testing.assert_array_equal(p, self.positions[:, self.meta.pcp.order])
            if i == 0:
                coords, query = p, q
            self.assertIs(coords, p)
            self.assertIs(query, q)
        self.assertEqual(self.gather.call_count, 12 + 1)
        self.assertEqual(self.prepare.call_count, 1)

    def test_fresh_inputs_and_capture(self):
        def layer(ratio=4):
            return self.run_layer(self.context, self.meta, self.keys, self.positions, ratio)

        _, p, q = layer()
        self.assertIsNot(layer(8)[2], q)
        self.meta.seq_lens = self.meta.seq_lens.copy()
        self.assertIsNot(layer()[2], q)
        self.assertIs(layer()[1], p)
        self.positions = self.positions[0]
        self.meta.pcp = NS(order=[1, 2, 0])
        np.testing.assert_array_equal(layer()[1], self.positions[self.meta.pcp.order])
        prior = layer()
        self.context.cudagraph_runtime_mode = "full"
        self.assertIsNot(layer()[1], prior[1])
        self.assertIsNot(layer()[2], prior[2])
        self.context = NS(additional_kwargs={}, cudagraph_runtime_mode="none")
        self.positions += 9
        _, p, q = layer()
        np.testing.assert_array_equal(p, self.positions[self.meta.pcp.order])
        self.assertIsNot(q, prior[2])

    def test_rank_local_stream_and_storage_cannot_add_collectives(self):
        producer = self.stream
        _, coords, query = self.run_layer(
            self.context, self.meta, self.keys, self.positions, 4
        )
        self.stream = NS(cuda_stream=2, wait_stream=Mock())
        _, other, other_query = self.run_layer(
            self.context, self.meta, self.keys, self.positions.copy(), 4
        )
        self.stream.wait_stream.assert_called_once_with(producer)
        self.assertIs(coords.consumer, self.stream)
        self.assertIs(coords, other)
        self.assertIsNot(query, other_query)
        self.assertEqual(self.gather.call_count, 3)

    def test_empty_rank_still_gathers(self):
        self.meta.num_actual_tokens = 0
        _, _, q = self.run_layer(self.context, self.meta, self.keys, self.positions, 4)
        self.assertIsNone(q)
        self.assertEqual(self.gather.call_count, 2)
        self.prepare.assert_not_called()
