# SPDX-License-Identifier: Apache-2.0
"""Portable byte-layout contracts; native Core views are tested separately."""
import ast
import math
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das'
          / 'models/hy_v4_flash/hisparse_planner_compat.py')
node = next(n for n in ast.parse(SOURCE.read_text(encoding='utf-8')).body
            if isinstance(n, ast.FunctionDef) and n.name == '_align_device_backing')
namespace = {'math': math, 'replace': replace}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), namespace)  # noqa: S102
align_backing = namespace['_align_device_backing']


@dataclass
class TensorPlacement:
    size: int
    host_resident: bool
    offset: int = 41984
    layer_stride: int = 41984
    block_stride: int = 1385472


@dataclass
class Plan:
    num_blocks: int
    kv_cache_tensors: list
    host_num_blocks: int = 17050


class TestHiSparseBackingAlignment(unittest.TestCase):
    def test_all_rocm_page_residues_preserve_blocks_and_host(self):
        for blocks in (1, 2, 3, 4, 9300, 21884, 21885, 21886, 21887):
            with self.subTest(blocks=blocks):
                size = blocks * 1385472
                host = TensorPlacement(8589926400, True)
                original = Plan(blocks, [host, TensorPlacement(size, False)])
                result = align_backing(original, {41984})
                device = result.kv_cache_tensors[1]
                self.assertEqual(device.size % 4096, 0)
                self.assertEqual(device.size % 41984, 0)
                self.assertGreaterEqual(device.size, size)
                self.assertLess(device.size - size, 167936)
                self.assertEqual(result.num_blocks, blocks)
                self.assertEqual(result.host_num_blocks, 17050)
                self.assertIs(result.kv_cache_tensors[0], host)
                self.assertEqual(original.kv_cache_tensors[1].size, size)
                self.assertEqual((device.offset, device.layer_stride, device.block_stride),
                                 (41984, 41984, 1385472))

    def test_every_device_tensor_keeps_one_shared_backing_size(self):
        plan = Plan(21887, [TensorPlacement(8589926400, True),
                           TensorPlacement(21887 * 1385472, False),
                           TensorPlacement(21887 * 1385472, False, offset=0)])
        result = align_backing(plan, {41984})
        self.assertEqual(len({t.size for t in result.kv_cache_tensors
                              if not t.host_resident}), 1)
        self.assertEqual(result.kv_cache_tensors[2].offset, 0)

    def test_aligned_allocation_and_host_only_plan_keep_identity(self):
        plan = Plan(9300, [TensorPlacement(9300 * 1385472, False)])
        self.assertIs(align_backing(plan, {41984}), plan)
        host = Plan(17050, [TensorPlacement(8589926400, True)])
        self.assertIs(align_backing(host, {41984}), host)

    def test_all_requested_native_page_sizes_are_preserved(self):
        plan = Plan(5, [TensorPlacement(5 * 1385472, False)])
        result = align_backing(plan, {41984, 73728})
        size = result.kv_cache_tensors[0].size
        for divisor in (4096, 41984, 73728):
            self.assertEqual(size % divisor, 0)


if __name__ == '__main__':
    unittest.main()
