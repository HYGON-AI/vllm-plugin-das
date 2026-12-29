# SPDX-License-Identifier: Apache-2.0
"""CPU prefix semantics and actual vendor-call boundary; not GPU qualification."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

SOURCE = (Path(__file__).resolve().parents[2]
          / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')
SPEC = importlib.util.spec_from_file_location('_prefix_leaf', SOURCE / 'prefill_indices.py')
leaf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(leaf)


def test_mask_keeps_attention_output_lse_duplicates_and_empty_rows():
    rng = torch.Generator().manual_seed(1222)
    indices = torch.randint(0, 23, (9, 1, 32), generator=rng, dtype=torch.int32)
    indices[1, 0, :3] = torch.tensor([-1, 24, 2])
    indices[4, 0, :2] = 3  # Duplicate selected tokens retain their multiplicity.
    lengths = torch.tensor([0, 1, 2, 7, 16, 17, 23, 31, 32], dtype=torch.int32)
    original = indices.clone()
    private = leaf.mask_prefill_index_prefix(indices, lengths)
    assert private.data_ptr() != indices.data_ptr()
    assert torch.equal(indices, original)
    q = torch.randn(9, 3, 8, generator=rng, dtype=torch.float64)
    kv = torch.randn(23, 8, generator=rng, dtype=torch.float64)
    sink = torch.tensor([-torch.inf, 1., torch.inf], dtype=torch.float64)

    def attention(ix, valid_prefix=None):
        ids = ix[:, 0].long()
        selected = kv[ids.clamp(0, 22)]
        valid = (ids >= 0) & (ids < 23)
        if valid_prefix is not None:
            valid &= torch.arange(32)[None] < valid_prefix[:, None]
        scores = torch.einsum('rhd,rkd->rhk', q, selected)
        scores.masked_fill_(~valid[:, None], -torch.inf)
        lse = scores.logsumexp(-1)
        weights = scores.softmax(-1).nan_to_num()
        output = torch.einsum('rhk,rkd->rhd', weights, selected)
        scale = torch.sigmoid(lse-sink).masked_fill(~valid.any(-1)[:, None], 0)
        return output * scale[..., None], lse

    for expected, actual in zip(attention(indices, lengths), attention(private)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.fixture
def actual_call(monkeypatch):
    package = '_dsa_resident_prefix_test'
    parent = ModuleType(package)
    parent.__path__ = []
    monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setitem(sys.modules, package + '.prefill_indices', leaf)
    for key in ('FLASH_MLA_DISABLE_DSA_MLS_PREFILL', 'FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL',
                'FLASH_MLA_DSA_FP8_QK'):
        monkeypatch.delenv(key, raising=False)
    tree = ast.parse((SOURCE / 'sparse_backend.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlashSparseImpl')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_bf16_flash_mla_kernel')
    ns = {'torch': torch, 'F': F, 'os': os, '__package__': package,
          'logger': NS(info_once=lambda *args: None)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE / 'sparse_backend.py'), 'exec'), ns)
    calls = []

    def vendor(q, kv, indices, scale, **kwargs):
        calls.append(dict(q=q, kv=kv, indices=indices, **kwargs))
        return torch.zeros((*q.shape[:2], 512), dtype=q.dtype), None, torch.zeros(q.shape[:2])

    def invoke(*, enabled=True, topk=2048):
        owner = NS(_hcu_ops=NS(sparse_fwd=vendor), prefill_padding=64,
                   _hcu_p_dsa_resident_prefill=enabled, softmax_scale=.1,
                   _sinks_for_query=lambda q, axis, heads: torch.ones(heads))
        q = torch.ones((3, 32, 576), dtype=torch.bfloat16)
        kv = torch.ones((23, 576), dtype=q.dtype)
        indices = torch.arange(topk, dtype=torch.int32)[None].expand(3, -1).clone() % 23
        lengths = torch.tensor([0, 1, topk], dtype=torch.int32)
        before = indices.clone()
        result = ns[fn.name](owner, q, kv, indices, lengths)
        assert torch.equal(indices, before)
        assert result[0].shape == (3, 32, 512)
        return calls[-1], indices, lengths
    return invoke


def test_actual_leaf_passes_masked_private_indices_and_retains_sink(actual_call):
    call, indices, lengths = actual_call()
    assert call['topk_length'] is None
    assert call['indices'].data_ptr() != indices.data_ptr()
    assert torch.equal(call['indices'], leaf.mask_prefill_index_prefix(indices[:, None], lengths))
    assert call['attn_sink'].shape == (64,)
    assert call['q'].shape == (3, 64, 576)


def test_disabled_trial_keeps_original_valid_counts(actual_call):
    call, indices, lengths = actual_call(enabled=False)
    assert call['topk_length'] is lengths
    assert torch.equal(call['indices'][:, 0], indices)


def test_window_width_does_not_enter_dsa_conversion(actual_call):
    call, indices, lengths = actual_call(topk=512)
    assert call['topk_length'] is lengths
    assert torch.equal(call['indices'][:, 0], indices)


@pytest.mark.parametrize('key,value', [
    ('FLASH_MLA_DISABLE_DSA_MLS_PREFILL', '1'),
    ('FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL', '0'),
    ('FLASH_MLA_DSA_FP8_QK', '1'),
])
def test_vendor_policy_switches_preserve_original_fallback(actual_call, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    call, indices, lengths = actual_call()
    assert call['topk_length'] is lengths
    assert torch.equal(call['indices'][:, 0], indices)
