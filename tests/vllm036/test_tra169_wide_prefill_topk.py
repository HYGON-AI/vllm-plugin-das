# SPDX-License-Identifier: Apache-2.0
"""Run the Plugin's FP4 execute loop without Torch or a checkout of Adapter."""
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
FP4_LIGHTOP = ROOT / 'adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py'


class Tra169WidePrefillDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(FP4_LIGHTOP.read_text(encoding='utf-8'))
        execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        cls.code = compile(ast.Module(body=[execute], type_ignores=[]), str(FP4_LIGHTOP), 'exec')

    def run_prefill(self, width, budget, pages, *, k=512, wide_ok=True,
                    candidate=False, custom_ops=True):
        capacity = budget * 1024**2 // (4 * max(width, 32768))
        total = capacity + 1
        layer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix='layer', kv_cache=MagicMock()),
            topk_indices_buffer=MagicMock(), topk_tokens=k, max_model_len=width,
            candidate_blocks=MagicMock() if candidate else None, candidate_write=False,
            candidate_block_size=8, fp4_max_logits_bytes=budget * 1024**2,
            fp4_widen_short_prefill=False,
        )
        chunk = SimpleNamespace(token_start=0, token_end=total, total_seq_lens=width,
                                cu_seqlen_ks=MagicMock(), cu_seqlen_ke=MagicMock())
        meta = SimpleNamespace(num_decode_tokens=0, prefill=SimpleNamespace(chunks=[chunk]))
        scores = [MagicMock(shape=(rows, width)) for rows in (capacity, 1)]
        provider = Mock(prefill=Mock(side_effect=scores))
        wide = Mock(return_value=wide_ok)
        fallback = Mock()
        columns = MagicMock()
        columns.__getitem__.return_value.__ge__.return_value = 'invalid_tail'
        ns = dict(
            __package__='tra169_test', torch=Mock(arange=Mock(return_value=columns)),
            get_forward_context=lambda: SimpleNamespace(attn_metadata={'layer': meta}),
            cache_view=lambda cache: cache, physical_page_records=lambda cache: 64,
            _validate=Mock(), providers=lambda: provider, active_prefill_pages=lambda: pages,
            prefill_chunk_rows=Mock(return_value=capacity), _gather_prefill_chunk=Mock(),
            _zero_starts=Mock(), optional_adapter_module=lambda name: SimpleNamespace(
                select_wide_prefill_topk=wide),
        )
        exec(self.code, ns)
        with patch.dict(sys.modules, {'tra169_test.v41_indexer': SimpleNamespace(_select=fallback)}):
            with patch.dict(os.environ, {
                    'VLLM_HCU_USE_CUSTOM_OPS': '1' if custom_ops else '0'}):
                ns['execute'](layer, MagicMock(shape=(total, 1)), MagicMock(), MagicMock())
        self.assertEqual(provider.prefill.call_count, 2)
        self.assertEqual(ns['_zero_starts'].call_count, 2)
        return wide, fallback, scores

    def test_master_switch_disables_fp4_wide_topk(self):
        wide, fallback, scores = self.run_prefill(
            524288, 128, None, custom_ops=False)
        wide.assert_not_called()
        self.assertEqual(fallback.call_count, 2)
        for logits in scores:
            logits.masked_fill_.assert_called_once()

    def test_real_chunk_loop_masks_only_declined_wide_rows(self):
        for budget in (32, 128):
            for width in (32768, 32772, 65536, 98304, 131072, 262144, 524288):
                for prefix in (None, False, True):
                    pages = None if prefix is None else SimpleNamespace(has_cached_prefix=prefix)
                    for ok in (True, False):
                        with self.subTest(width=width, budget=budget, prefix=prefix, ok=ok):
                            wide, fallback, scores = self.run_prefill(width, budget, pages, wide_ok=ok)
                            self.assertEqual(wide.call_count, int(width > 32768))
                            if width > 32768:
                                self.assertIs(wide.call_args.args[0], scores[0])
                            first = 1 if width > 32768 and ok else 0
                            self.assertEqual([c.args[0] for c in fallback.call_args_list], scores[first:])
                            for call in fallback.call_args_list:
                                self.assertFalse(call.kwargs.get('bounded', False))
                                self.assertIsNone(call.args[4])
                            for i, logits in enumerate(scores):
                                if width > 32768 and i >= first:
                                    logits.masked_fill_.assert_called_once_with('invalid_tail', -float('inf'))
                                else:
                                    logits.masked_fill_.assert_not_called()

    def test_other_k_and_candidate_read(self):
        for k in (1024, 2048):
            wide, fallback, scores = self.run_prefill(524288, 128, None, k=k)
            wide.assert_not_called()
            self.assertEqual(fallback.call_count, 2)
            for call, logits in zip(fallback.call_args_list, scores):
                self.assertFalse(call.kwargs.get('bounded', False))
                logits.masked_fill_.assert_called_once_with('invalid_tail', -float('inf'))
        wide, fallback, scores = self.run_prefill(524288, 128, None, candidate=True)
        wide.assert_not_called()
        self.assertEqual(fallback.call_count, 2)
        for call, logits in zip(fallback.call_args_list, scores):
            self.assertTrue(call.kwargs['bounded'])
            self.assertIsNotNone(call.args[4])
            logits.masked_fill_.assert_not_called()


if __name__ == '__main__':
    unittest.main()
