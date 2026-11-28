# SPDX-License-Identifier: Apache-2.0
import importlib.util, os, types, unittest
from pathlib import Path
from unittest.mock import patch
p = Path(__file__).resolve().parents[2] / 'vllm_hcu/v1/attention/ops/decode_scorer_group.py'
spec = importlib.util.spec_from_file_location('candidate_group', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def desc(count, mode='FULL'):
    return types.SimpleNamespace(cg_mode=types.SimpleNamespace(name=mode), uniform_token_count=count)

class Test(unittest.TestCase):

    def test_no_scope_independent(self):
        self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_uniform_full_group4(self):
        with m.uniform_decode_scorer_scope(desc(8)):
            self.assertEqual(m.decode_scorer_group_size(64, 32), 4)

    def test_varlen_full_not_grouped(self):
        with m.uniform_decode_scorer_scope(desc(None)):
            self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_mixed_piecewise_not_grouped(self):
        with m.uniform_decode_scorer_scope(desc(8, 'PIECEWISE')):
            self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_nested_restored(self):
        with m.uniform_decode_scorer_scope(desc(8)):
            with m.uniform_decode_scorer_scope(desc(None)):
                self.assertEqual(m.decode_scorer_group_size(64, 32), 1)
            self.assertEqual(m.decode_scorer_group_size(64, 32), 4)
        self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_exception_restored(self):
        try:
            with m.uniform_decode_scorer_scope(desc(8)):
                raise ValueError('expected')
        except ValueError:
            pass
        self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_shape_guards(self):
        with m.uniform_decode_scorer_scope(desc(8)):
            for rows, heads in [(63, 32), (0, 32), (64, 16), (64, 64)]:
                self.assertEqual(m.decode_scorer_group_size(rows, heads), 1)

    def test_other_uniform_query_counts(self):
        for count in [1, 4, 7, None]:
            with m.uniform_decode_scorer_scope(desc(count)):
                self.assertEqual(m.decode_scorer_group_size(64, 32), 1)

    def test_rollback(self):
        with patch.dict(os.environ, {'VLLM_HCU_INDEXER_GROUPED_REUSE': '0'}), m.uniform_decode_scorer_scope(desc(8)):
            self.assertEqual(m.decode_scorer_group_size(64, 32), 1)
if __name__ == '__main__':
    unittest.main(verbosity=2)
