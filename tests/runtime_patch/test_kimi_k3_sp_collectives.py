# SPDX-License-Identifier: Apache-2.0
import importlib.util, os, sys, types, unittest
from pathlib import Path
from unittest.mock import patch
P = Path(__file__).resolve().parents[2] / 'vllm_hcu/patch/worker/op_opt/_kimi_k3_sp_collectives.py'

class Tensor:
    is_cuda = True

    def __init__(self, shape=(64, 7168), dtype='bf16', contiguous=True):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.contiguous = contiguous
        self.marker = None

    def is_contiguous(self):
        return self.contiguous

    def view(self, dtype):
        shape = (*self.shape[:-1], self.shape[-1] * self.element_size() // {'bf16': 2, 'fp16': 2, 'fp32': 4, 'i8': 1}[dtype])
        return Tensor(shape, dtype, self.contiguous)

    def numel(self):
        import math
        return math.prod(self.shape)

    def element_size(self):
        return {'bf16': 2, 'fp16': 2, 'fp32': 4, 'i8': 1, 'i64': 8}[self.dtype]

    def new_empty(self, shape):
        return Tensor(shape, self.dtype)

class Native:
    disabled = False
    world_size = 4
    fully_connected = True

    def __init__(self):
        self._pool = {'input': types.SimpleNamespace(max_size=128 * 1024 * 1024)}
        self.calls = []

    def _should_custom_ar(self, x, limit):
        return x.numel() * x.element_size() % 16 == 0 and x.numel() * x.element_size() <= limit

    def should_custom_ag(self, x):
        return x.numel() * x.element_size() % 16 == 0

    def reduce_scatter(self, x, out, registered):
        self.calls.append(('rs', registered))
        out.marker = 'rs'
        return None

    def all_gather_unreg(self, x, out, dim):
        self.calls.append(('ag', dim))
        out.marker = 'ag'
        return out

class Test(unittest.TestCase):

    def setUp(self):
        self.native = Native()
        self.capturing = True
        self.gfx = True
        self.comm = types.SimpleNamespace(aiter_ar_comm=types.SimpleNamespace(aiter_ca=self.native))
        torch = types.ModuleType('torch')
        torch.Tensor = Tensor
        torch.float16 = 'fp16'
        torch.bfloat16 = 'bf16'
        torch.float32 = 'fp32'
        torch.int8 = 'i8'
        torch.cuda = types.SimpleNamespace(is_current_stream_capturing=lambda: self.capturing)
        d = types.ModuleType('vllm.distributed')
        d.get_tp_group = lambda: types.SimpleNamespace(device_communicator=self.comm)
        h = types.ModuleType('vllm_hcu.platforms.hcu')
        h.on_gfx938 = lambda: self.gfx
        self.modules = patch.dict(sys.modules, {'torch': torch, 'vllm.distributed': d, 'vllm_hcu.platforms.hcu': h})
        self.modules.start()
        self.env = patch.dict(os.environ, {'VLLM_HCU_K3_SP_MOE_AITER_COLLECTIVES': '1'})
        self.env.start()
        spec = importlib.util.spec_from_file_location('candidate_sp', P)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def tearDown(self):
        self.env.stop()
        self.modules.stop()

    def runop(self, kind='reduce_scatter', x=None, tp=4):
        return self.mod.try_sp_collective(x or Tensor(), tp, kind)

    def test_native_none_return_is_success_and_no_alias(self):
        x = Tensor()
        out = self.runop(x=x)
        self.assertIsNot(out, x)
        self.assertEqual(out.shape, (16, 7168))
        self.assertEqual(out.marker, 'rs')
        self.assertEqual(self.native.calls, [('rs', False)])

    def test_gather_rank_major_shape(self):
        self.assertEqual(self.runop('all_gather', Tensor((16, 7168))).shape, (64, 7168))

    def test_gather_packed_int8(self):
        self.assertEqual(self.runop('all_gather', Tensor((16, 7172), 'i8')).shape, (64, 7172))

    def test_unaligned_packet_falls_back_before_native(self):
        self.assertIsNone(self.runop('all_gather', Tensor((1, 7172), 'i8')))
        self.assertEqual(self.native.calls, [])

    def test_eager_preserves_phase_routing(self):
        self.capturing = False
        self.assertIsNone(self.runop())
        self.assertEqual(self.native.calls, [])

    def test_rollback(self):
        os.environ['VLLM_HCU_K3_SP_MOE_AITER_COLLECTIVES'] = '0'
        self.assertIsNone(self.runop())

    def test_no_existing_communicator(self):
        self.comm.aiter_ar_comm = None
        self.assertIsNone(self.runop())

    def test_wrong_world(self):
        self.assertIsNone(self.runop(tp=2))
        self.native.world_size = 8
        self.assertIsNone(self.runop())

    def test_other_device(self):
        self.gfx = False
        self.assertIsNone(self.runop())

    def test_disabled_or_not_fully_connected(self):
        self.native.disabled = True
        self.assertIsNone(self.runop())
        self.native.disabled = False
        self.native.fully_connected = False
        self.assertIsNone(self.runop())

    def test_unshardable_rows(self):
        self.assertIsNone(self.runop(x=Tensor((63, 7168))))

    def test_unsupported_reduce_dtype(self):
        self.assertIsNone(self.runop(x=Tensor(dtype='i8')))

    def test_noncontiguous_declined_before_native(self):
        self.assertIsNone(self.runop(x=Tensor(contiguous=False)))

    def test_actual_pool_limit_reduce(self):
        self.native._pool['input'].max_size = 64
        self.assertIsNone(self.runop())

    def test_actual_pool_limit_gather(self):
        self.native._pool['input'].max_size = 64
        self.assertIsNone(self.runop('all_gather'))

    def test_unavailable_native_method(self):
        self.native.reduce_scatter = None
        self.assertIsNone(self.runop())
if __name__ == '__main__':
    unittest.main(verbosity=2)
