"""Physical sparse-MLA inputs, CPU gathers and exact call-site shape."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.device_adapter import PackedRowLayout
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.sparse_gather import HostRowSource, register_row_source
from vllm_hcu.hisparse.submission import Deferred
from vllm_hcu.hisparse.integration.attention_patch import prepare_layer, forward_hook


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def layout(dtype='fp8_ds_mla', padding=0):
    typ = torch.uint8 if dtype == 'fp8_ds_mla' else torch.float16
    raw = torch.arange(256, dtype=torch.uint8)
    view = PagedCacheView.bind(raw, dtype=typ, row_width=4, byte_offset=0,
        block_stride=(2 + padding) * 4 * typ.itemsize, num_blocks=4, block_size=2)
    return PackedRowLayout.from_paged_view(view, dtype)


@pytest.mark.parametrize('dtype', ['fp8_ds_mla', 'fp16'])
@pytest.mark.parametrize('padding', [0, 2])
def test_logical_gather_byte_equal_to_explicit_request_loop(dtype, padding):
    l = layout(dtype, padding)
    ids = torch.tensor([[0, 3, -1, 2], [1, 1, 0, 6]], dtype=torch.int32)
    reqs, table = torch.tensor([1, 0]), torch.tensor([[3, 1], [2, 3]])
    original = l.row_cache.clone()
    source_ids = torch.tensor([3*l.block_stride_rows, 3*l.block_stride_rows+1])
    source = HostRowSource(source_ids, original[source_ids].clone())
    l.row_cache[source_ids] = 0
    result = prepare_layer(l, ids, reqs, table, block_size=2, host_source=source)
    expected_rows, expected_values = [], []
    for query, rid in zip(ids.tolist(), reqs.tolist()):
        row_ids, values = [], []
        for token in query:
            row = int(table[rid, token//2])*l.block_stride_rows+token%2 if 0 <= token < 4 else -1
            row_ids.append(row)
            values.append(original[row] if row >= 0 else torch.zeros(4, dtype=l.pages.dtype))
        expected_rows.append(row_ids); expected_values.append(torch.stack(values))
    assert result.global_ids.tolist() == expected_rows
    actual = result.cache.reshape(-1, 4)[result.indices.long()]
    assert torch.equal(actual.view(torch.uint8), torch.stack(expected_values).view(torch.uint8))
    unique = sorted({r for rows in expected_rows for r in rows if r >= 0})
    assert result.indices.tolist() == [[unique.index(r) if r >= 0 else -1 for r in rows]
                                       for rows in expected_rows]
    assert result.valid_counts.tolist() == [3, 3]


def test_registry_source_is_used_and_not_replaced():
    l = layout()
    ids = torch.tensor([2, 3])
    source = HostRowSource(ids, torch.full((2, 4), 123, dtype=torch.uint8))
    register_row_source(l.row_cache, source)
    try:
        r = prepare_layer(l, torch.tensor([[0, 1]]), torch.tensor([0]), torch.tensor([[1]]), block_size=2)
        assert bool((r.cache.reshape(-1, 4)[r.indices] == 123).all())
    finally:
        register_row_source(l.row_cache, None)


@pytest.mark.parametrize('positions,table', [([[-4, -1]], [[1]]), ([[0, 1]], [[0]]),
                                              ([[0, 9]], [[-1]]), ([[]], [[]])])
def test_invalid_null_negative_and_empty_are_zero_sentinel(positions, table):
    l = layout()
    r = prepare_layer(l, torch.tensor(positions, dtype=torch.int64), torch.tensor([0]),
                      torch.tensor(table, dtype=torch.int64), block_size=2)
    assert r.valid_counts.tolist() == [0]
    assert not bool(r.cache.any())


def test_blocked_plan_never_calls_inner():
    result = forward_hook(None, None, None, 1.0, inner=lambda *a, **k: pytest.fail('forward ran'),
        residency_plan=SimpleNamespace(blocked_pages={'r': (1,)}))
    assert isinstance(result, Deferred) and result.reason == 'blocked_pages'


def test_forward_hook_preserves_kernel_shape_and_matches_gather():
    l = layout()
    ids = torch.tensor([[[2, -1, 7]]])
    q = torch.zeros(1, 1, 4)
    lengths = torch.tensor([2])
    def kernel(q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, config=None, *, backend=None):
        assert kv.ndim == 3 and kv.shape[1] == 1
        assert topk_length is lengths and sm_scale == 0.5
        return kv.reshape(-1, 4)[indices], indices, q
    values, remapped, returned_q = forward_hook(q, l.row_cache.view(-1, 1, 4), ids, 0.5,
                                               topk_length=lengths, inner=kernel, layout=l)
    assert returned_q is q
    assert torch.equal(values[0, 0, 0], l.row_cache[2])
    assert torch.equal(values[0, 0, 2], l.row_cache[7])
    assert not bool(values[0, 0, 1].any())
    assert remapped.tolist() == [[[0, -1, 1]]]


@pytest.mark.parametrize('entry', ['prepare', 'forward'])
def test_cuda_placement_double_rejected_without_operations(entry):
    fake = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    l = layout()
    with pytest.raises(NotImplementedError, match='CUDA'):
        if entry == 'prepare':
            prepare_layer(l, fake, None, None, block_size=2)
        else:
            forward_hook(fake, None, None, 1, inner=None)


def test_disabled_identity_path_does_not_inspect_inputs(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    poison = object()
    r = prepare_layer(poison, poison, poison, poison, block_size=poison)
    assert r.cache is poison and r.indices is poison
    def inner(q, kv, indices, sm_scale, **kwargs):
        assert q is kv is indices is sm_scale is poison
        return poison
    assert forward_hook(poison, poison, poison, poison, inner=inner) is poison


def test_forward_signature_matches_plugin_call_site():
    import inspect
    path = Path(__file__).resolve().parents[2]/'vllm_hcu/v1/attention/ops/flashmla.py'
    tree = ast.parse(path.read_text())
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'flash_mla_sparse_fwd')
    signature = inspect.signature(forward_hook)
    assert [a.arg for a in original.args.args] == list(signature.parameters)[:8]
    assert original.args.kwonlyargs[0].arg == 'backend'


@pytest.mark.parametrize('entry', ['new_hook', 'installed_gather_wrapper'])
def test_negative_padding_never_becomes_a_softmax_key(entry):
    from vllm_hcu.hisparse.sparse_gather import wrap_sparse_fwd
    l = layout()
    l.row_cache.copy_(torch.arange(l.row_cache.numel(), dtype=torch.uint8).view_as(l.row_cache))
    indices = torch.tensor([[[2, -1, 3, -9]]])
    # With a zero query the valid keys have uniform attention weights. Making
    # padding a zero-valued real key changes the denominator and halves output.
    def reference_kernel(q, kv, indices, sm_scale, **kwargs):
        valid = indices[indices >= 0]
        return kv.reshape(-1, 4)[valid].float().mean(dim=0)
    expected = l.row_cache[2:4].float().mean(dim=0)
    if entry == 'new_hook':
        actual = forward_hook(torch.zeros(1, 1, 4), l.row_cache.view(-1, 1, 4), indices,
                              1.0, inner=reference_kernel, layout=l)
    else:
        actual = wrap_sparse_fwd(reference_kernel)(torch.zeros(1, 1, 4), l.row_cache, indices, 1.0)
    assert torch.equal(actual, expected)
