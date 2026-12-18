"""CPU tests for metadata ownership, changed tables and layer-specific payloads."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

if __package__:
    from . import test_dg_mqa as original
    from .index_step_variant import add_pages
else:
    import test_dg_mqa as original
    from index_step_variant import add_pages

spec = importlib.util.spec_from_file_location('step', original.MODEL/'pcp_index_step.py')
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)
api = {}
exec(compile(add_pages((original.MODEL/'indexpool_deepgemm.py').read_text()),
             'staged_deepgemm', 'exec'), api)


class TestStep(unittest.TestCase):
    def setUp(self):
        self.ctx = NS(additional_kwargs={})
        self.coords = torch.arange(30).reshape(3, 10)
        self.mapping = object()
        self.gather = Mock(side_effect=lambda x, m: x.clone())

    def enter(self, ordinal, mapping=None, stream=4, positions=None):
        return step.begin(self.ctx, (ordinal, 12), self.coords if positions is None else positions,
                          mapping or self.mapping, stream, self.gather)

    def test_same_buffer_new_values(self):
        for value in (1, 200000):
            self.coords.add_(value)
            for layer in range(12):
                result = self.enter(layer, positions=self.coords.view(3,10))
                self.assertTrue(torch.equal(result.positions, self.coords))
            self.assertEqual(self.ctx.additional_kwargs,{})
        self.assertEqual(self.gather.call_count,2)

    def test_fail_closed_without_extra_collective(self):
        with self.assertRaises(RuntimeError):
            self.enter(1)
        self.enter(0)
        for i, kw in [(2,{}),(1,dict(mapping=object())),(1,dict(stream=7)),
                      (1,dict(positions=self.coords.clone())),(1,dict(positions=self.coords.T))]:
            with self.assertRaises(RuntimeError):
                self.enter(i, **kw)
        self.assertEqual(self.gather.call_count,1)
        self.coords.fill_(7)
        self.assertTrue(self.enter(0).positions.eq(7).all())

    def test_recompute_when_metadata_changes(self):
        current = self.enter(0)
        f = Mock(side_effect=lambda *a: object())
        km = NS(query_start_loc=torch.arange(4), seq_lens=torch.arange(3), num_actual_tokens=3)
        ref = current.query(f, km, 4)
        self.assertIs(ref,current.query(f, km, 4))
        km.seq_lens = km.seq_lens.clone()
        ref2 = current.query(f, km, 4)
        self.assertIsNot(ref,ref2)
        self.assertIsNot(ref2,current.query(f,km,8))
        self.assertEqual(f.call_count,3)

    def test_cache_segments_never_kv(self):
        case = original.TestMqa()
        case.setUp()
        seen = []
        def scorer(q, kv, *a, **kw):
            seen.append(int(kv[0,0,0,0]))
            return torch.zeros(len(q[0]), case.width)
        def invoke(state, table):
            return api['score_deepgemm']((case.plan,scorer),case.q,case.cache,case.weights,
                         table,case.owner,case.bounds,case.width,12,case.select,step=state)
        with patch.dict(api, _segments=Mock(wraps=api['_segments'])):
            for i in range(12):
                case.cache[:,0,0] = i
                state=self.enter(i)
                invoke(state,case.table)
            self.assertEqual(seen,[i for i in range(12) for _ in range(2)])
            self.assertEqual(api['_segments'].call_count,1)
            self.assertEqual(invoke(state,case.table.clone())[1],2)
            self.assertEqual(api['_segments'].call_count,2)
            invalid=case.table.clone()
            invalid[0,0]=0
            with self.assertRaises(ValueError):
                invoke(state,invalid)
            case.table[2,2]=0
            with self.assertRaises(ValueError):
                invoke(self.enter(0),case.table)
            self.assertEqual(api['_segments'].call_count,4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
