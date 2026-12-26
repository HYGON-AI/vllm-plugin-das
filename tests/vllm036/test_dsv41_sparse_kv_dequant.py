# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DSV4.1 sparse KV dequantization small-Q padding and op loading."""
from __future__ import annotations

import sys
import types
import weakref
from importlib.machinery import PathFinder
from importlib.util import module_from_spec

import pytest
import torch

from hcu_vllm_das import dsv41

_DEQUANT = "hcu_vllm_das.dsv41.sparse_kv_dequant"


def _load_sparse_kv_dequant():
    """Execute a private copy so a stub-decorated kernel never enters the package."""
    spec = PathFinder.find_spec(_DEQUANT, dsv41.__path__)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = types.SimpleNamespace(constexpr=int)
    triton_utils.triton = types.SimpleNamespace(
        jit=lambda fn: fn,
        cdiv=lambda a, b: (a + b - 1) // b,
    )
    # The kernel uses a from-import. No need to create or mutate a vllm parent.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def sparse_kv_dequant(monkeypatch):
    module = _load_sparse_kv_dequant()
    monkeypatch.delenv(module.SPARSE_ENV, raising=False)
    monkeypatch.delenv(module.PAGED_ENV, raising=False)
    monkeypatch.delenv(module.PAD_SMALL_Q_ENV, raising=False)
    return module


def _load_workspace(monkeypatch, sparse_kv_dequant, rocm):
    spec = PathFinder.find_spec("hcu_vllm_das.dsv41.prefill_workspace", dsv41.__path__)
    assert spec is not None and spec.loader is not None
    workspace = module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, _DEQUANT, sparse_kv_dequant)
        patch.setitem(sys.modules, "vllm.models.deepseek_v41.amd", types.SimpleNamespace(rocm=rocm))
        patch.setitem(sys.modules, "vllm.forward_context",
                      types.SimpleNamespace(get_forward_context=lambda: None))
        spec.loader.exec_module(workspace)
    return workspace


def test_cpu_import_leaves_missing_modules_absent(monkeypatch):
    names = ("vllm", "vllm.triton_utils", _DEQUANT)
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(dsv41, "sparse_kv_dequant", raising=False)

    _load_sparse_kv_dequant()

    for name in names:
        assert name not in sys.modules
    assert not hasattr(dsv41, "sparse_kv_dequant")


def test_cpu_import_preserves_preloaded_modules(monkeypatch):
    parent = types.ModuleType("vllm")
    triton_utils = types.ModuleType("vllm.triton_utils")
    parent.triton_utils = triton_utils
    original = types.ModuleType(_DEQUANT)
    for module in (parent, triton_utils, original):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(dsv41, "sparse_kv_dequant", original, raising=False)

    assert _load_sparse_kv_dequant() is not original

    for module in (parent, triton_utils, original):
        assert sys.modules[module.__name__] is module
    assert parent.triton_utils is triton_utils
    assert dsv41.sparse_kv_dequant is original


def _setup_sparse_mocks(monkeypatch, sparse_kv_dequant, total_rows: int, recorded_calls: list):
    cache_2d = torch.zeros((4, 584 * 64), dtype=torch.uint8)

    def fake_sparse_op(
        cache_arg,
        full_ids,
        indices,
        lens,
        out_flat,
        topk,
        block_size,
        *,
        fp8_fnuz=False,
    ):
        recorded_calls.append(
            {
                'cache_2d': cache_arg,
                'full_ids': full_ids,
                'indices': indices,
                'lens': lens,
                'out_flat': out_flat,
                'topk': topk,
                'block_size': block_size,
                'fp8_fnuz': fp8_fnuz,
            }
        )

    monkeypatch.setattr(sparse_kv_dequant, '_load_ops', lambda: (fake_sparse_op, None))
    monkeypatch.setattr(
        sparse_kv_dequant,
        '_validate_common',
        lambda out, cache, seq_lens, block_table, block_size, max_gather_len: (
            cache_2d,
            total_rows,
        ),
    )
    monkeypatch.setattr(sparse_kv_dequant, '_supported_sparse_device', lambda idx: True)
    monkeypatch.setattr(
        sparse_kv_dequant,
        '_build_full_ids',
        lambda seq_lens, block_table, rows, stride, max_len, block_size, fill: torch.arange(
            rows, dtype=torch.int32
        ),
    )
    return cache_2d


def _make_dummy_inputs(total_rows: int):
    out = torch.empty((1, total_rows, 512), dtype=torch.bfloat16)
    cache = torch.empty((1, 64, 584), dtype=torch.uint8)
    seq_lens = torch.tensor([total_rows], dtype=torch.int32)
    block_table = torch.zeros((1, (total_rows + 63) // 64), dtype=torch.int32)
    return out, cache, seq_lens, block_table


@pytest.mark.parametrize(
    ('num_queries', 'width', 'topk', 'total_rows', 'expected_q_pad'),
    [
        (4, 2560, 2048, 98304, 48),
        (4, 2048, 2048, 98305, 49),
    ],
)
def test_pad_small_q_enabled_by_default(
    monkeypatch, sparse_kv_dequant, num_queries, width, topk, total_rows, expected_q_pad
):
    recorded = []
    _setup_sparse_mocks(monkeypatch, sparse_kv_dequant, total_rows, recorded)
    out, cache, seq_lens, block_table = _make_dummy_inputs(total_rows)

    combined_indices = torch.arange(num_queries * width, dtype=torch.int32).view(
        num_queries, width
    )
    combined_lens = torch.tensor([100, 2048, 512, 1024][:num_queries], dtype=torch.int32)
    orig_indices = combined_indices.clone()
    orig_lens = combined_lens.clone()

    ok = sparse_kv_dequant.try_sparse_dequant_compressed(
        out,
        cache,
        seq_lens,
        block_table,
        block_size=64,
        max_gather_len=total_rows,
        combined_indices=combined_indices,
        combined_lens=combined_lens,
        topk=topk,
        min_rows=1,
    )

    assert ok is True
    assert len(recorded) == 1
    call = recorded[0]
    padded_indices = call['indices']
    padded_lens = call['lens']

    assert padded_indices is not combined_indices
    assert padded_lens is not combined_lens
    assert padded_indices.shape == (expected_q_pad, width)
    assert padded_indices.dtype == torch.int32
    assert padded_indices.stride(1) == 1
    assert torch.equal(padded_indices[:num_queries], orig_indices)

    assert padded_lens.shape == (expected_q_pad,)
    assert padded_lens.dtype == torch.int32
    assert padded_lens.is_contiguous()
    assert torch.equal(padded_lens[:num_queries], orig_lens)
    assert torch.all(padded_lens[num_queries:] == 0)

    # Native precondition n <= q * topk is satisfied.
    assert total_rows <= padded_indices.shape[0] * topk
    assert call['out_flat'].shape == (total_rows, 1, 512)
    assert call['topk'] == topk
    assert call['fp8_fnuz'] is False

    # Caller inputs are untouched.
    assert combined_indices.shape == orig_indices.shape
    assert combined_lens.shape == orig_lens.shape
    assert torch.equal(combined_indices, orig_indices)
    assert torch.equal(combined_lens, orig_lens)


def test_pad_small_q_disabled_rejects_small_q(monkeypatch, sparse_kv_dequant):
    monkeypatch.setenv(sparse_kv_dequant.PAD_SMALL_Q_ENV, '0')
    recorded = []
    total_rows = 98304
    _setup_sparse_mocks(monkeypatch, sparse_kv_dequant, total_rows, recorded)
    out, cache, seq_lens, block_table = _make_dummy_inputs(total_rows)

    combined_indices = torch.zeros((4, 2560), dtype=torch.int32)
    combined_lens = torch.tensor([128, 128, 128, 128], dtype=torch.int32)

    ok = sparse_kv_dequant.try_sparse_dequant_compressed(
        out,
        cache,
        seq_lens,
        block_table,
        block_size=64,
        max_gather_len=total_rows,
        combined_indices=combined_indices,
        combined_lens=combined_lens,
        topk=2048,
        min_rows=1,
    )

    assert ok is False
    assert recorded == []


def test_regular_path_does_not_copy_or_pad(monkeypatch, sparse_kv_dequant):
    recorded = []
    total_rows = 8192
    _setup_sparse_mocks(monkeypatch, sparse_kv_dequant, total_rows, recorded)
    out, cache, seq_lens, block_table = _make_dummy_inputs(total_rows)

    combined_indices = torch.arange(4 * 2560, dtype=torch.int32).view(4, 2560)
    combined_lens = torch.tensor([2048, 2048, 2048, 2048], dtype=torch.int32)

    ok = sparse_kv_dequant.try_sparse_dequant_compressed(
        out,
        cache,
        seq_lens,
        block_table,
        block_size=64,
        max_gather_len=total_rows,
        combined_indices=combined_indices,
        combined_lens=combined_lens,
        topk=2048,
        min_rows=1,
    )

    assert ok is True
    assert len(recorded) == 1
    assert recorded[0]['indices'] is combined_indices
    assert recorded[0]['lens'] is combined_lens



@pytest.mark.parametrize(
    ("backend", "failure"),
    [
        ("sparse", "padded_indices"),
        ("sparse", "padded_lens"),
        ("sparse", "full_ids"),
        ("sparse", "native_workspace"),
        ("paged", "full_ids"),
    ],
)
def test_temporary_oom_falls_back_to_existing_gather(
    monkeypatch, sparse_kv_dequant, backend, failure
):
    total_rows = 8
    calls = []
    _setup_sparse_mocks(monkeypatch, sparse_kv_dequant, total_rows, calls)
    out, cache, seq_lens, block_table = _make_dummy_inputs(total_rows)
    indices = torch.tensor([[1, 2]], dtype=torch.int32)
    lengths = torch.tensor([2], dtype=torch.int32)
    temporaries = []

    def allocation(name, allocate):
        def inject_oom(*args, **kwargs):
            if name == failure:
                raise torch.OutOfMemoryError(f"injected {name} OOM")
            result = allocate(*args, **kwargs)
            temporaries.append(weakref.ref(result))
            return result

        return inject_oom

    def existing_gather(out_arg, *args):
        assert out_arg is out
        assert all(ref() is None for ref in temporaries)
        out_arg.fill_(3)

    fake_rocm = types.SimpleNamespace(dequantize_and_gather_k_cache=existing_gather)
    monkeypatch.setattr(
        sparse_kv_dequant, "_build_full_ids",
        allocation("full_ids", sparse_kv_dequant._build_full_ids),
    )
    if backend == "paged":
        from hcu_vllm_das import adapter_api
        from hcu_vllm_das.dsv41 import kv_gather

        monkeypatch.setitem(sys.modules, _DEQUANT, sparse_kv_dequant)
        monkeypatch.setitem(
            sys.modules, "vllm.models.deepseek_v41.amd", types.SimpleNamespace(rocm=fake_rocm)
        )
        monkeypatch.setattr(sparse_kv_dequant, "paged_min_rows", lambda: 1)
        monkeypatch.setattr(
            sparse_kv_dequant, "_load_ops", lambda: (None, lambda *args: calls.append(args)),
        )
        adapter = types.SimpleNamespace(try_gather_compressed_prefill=lambda *args: False)
        monkeypatch.setattr(adapter_api, "optional_adapter_module", lambda name: adapter)
        kv_gather.install_compressed_prefill_gather()
        fake_rocm.dequantize_and_gather_k_cache(
            out, cache, seq_lens, None, block_table, 64, 0, False, total_rows,
        )
    else:
        prefill = _load_workspace(monkeypatch, sparse_kv_dequant, fake_rocm)
        monkeypatch.setattr(sparse_kv_dequant, "sparse_min_rows", lambda: 1)
        monkeypatch.setattr(torch, "empty", allocation("padded_indices", torch.empty))
        monkeypatch.setattr(torch, "zeros", allocation("padded_lens", torch.zeros))
        if failure == "native_workspace":
            def fail_sparse_op(*args, **kwargs):
                assert len(temporaries) == 3
                assert all(ref() is not None for ref in temporaries)
                raise torch.OutOfMemoryError("injected native workspace OOM")

            monkeypatch.setattr(sparse_kv_dequant, "_load_ops", lambda: (fail_sparse_op, None))
        # Exhaust the configured reuse pool before injecting a sparse OOM.
        monkeypatch.setenv("HCU_DSV41_PREFILL_KV_BUDGET_MB", "1536")
        source = types.SimpleNamespace(used=1536 * 1024**2, buffers={})
        state = types.SimpleNamespace(
            source=source, buffer=None, pending_swa=None,
            pending_compressed=(out, cache, seq_lens, block_table, 64, total_rows, "key"),
        )
        prefill._flush_prepared_pending(state, indices, lengths, 2)

    assert calls == []
    assert torch.all(out == 3)


@pytest.mark.parametrize(
    ("queries", "prior_bytes", "kv_space", "expected_calls"),
    [
        (4096, 0, True, ["sparse"]),
        (6543, 0, True, ["sparse"]),  # Last 641-int32 row that fits in 16 MiB.
        (6544, 0, True, ["dense"]),
        (8192, 0, True, ["dense"]),
        (4096, 16 * 1024**2 - 4096 * 641 * 4, True, ["sparse"]),  # Exact fit.
        (4096, 6 * 1024**2, True, ["dense"]),  # Earlier chunks consumed the budget.
        (4096, 0, False, ["sparse", "sparse"]),
        (8192, 0, False, ["sparse", "sparse"]),
    ],
)
def test_two_layers_share_kv_across_selector_budget(
    monkeypatch, sparse_kv_dequant, queries, prior_bytes, kv_space, expected_calls
):
    calls, selectors, swa_writes = [], [], []
    topk, window, ratio = 512, 128, 2
    rows = 82176  # 80.25 MiB of BF16 KV. Touch only the two sentinel rows.
    out = torch.empty((1, rows, 512), dtype=torch.bfloat16)
    table = torch.tensor([[1]], dtype=torch.int32)
    cache = torch.empty(1)
    seq = torch.tensor([rows - window], dtype=torch.int32)
    counts = torch.tensor([window], dtype=torch.int32)
    starts = torch.tensor([0, queries], dtype=torch.int32)
    topk_ids = torch.empty((queries, topk), dtype=torch.int32)

    def combine(*args):
        indices = torch.empty((queries, topk + window), dtype=torch.int32)
        lengths = torch.empty(queries, dtype=torch.int32)
        selectors.extend((weakref.ref(indices), weakref.ref(lengths)))
        return indices, lengths

    def sparse(target, *args):
        calls.append("sparse")
        target[0, 0, 0] = 7
        return True

    def gather(target, cache, seq, gather_lens, *args):
        if gather_lens is None:
            calls.append("dense")
            target[0, 0, 0] = 7
        else:
            swa_writes.append(target.data_ptr())
            target[0, -1, 0] = len(swa_writes)

    rocm = types.SimpleNamespace(dequantize_and_gather_k_cache=gather)
    ws = _load_workspace(monkeypatch, sparse_kv_dequant, rocm)
    ws.can_defer_sparse_dequant = lambda *args: True
    ws.try_sparse_dequant_compressed = sparse
    monkeypatch.setitem(
        sys.modules, "vllm.models.deepseek_v41.common.ops.cache_utils",
        types.SimpleNamespace(combine_topk_swa_indices=combine),
    )
    if not kv_space:
        ws._BUDGET = 0
    source = ws._Source("kv", cache, None)
    batch = ws._SelectorBatch(None, "index", None, topk_ids, None, 0)
    batch.bytes = prior_bytes
    selector_bytes = queries * (topk + window + 1) * 4
    fits = selector_bytes <= 16 * 1024**2 - prior_bytes

    def read_layer():
        state = ws._ChunkReads(source, (rows,), ratio)
        state.chunks = [(0, 1, rows - window, rows)]
        scope = ws._scope.set(state)
        token = ws._selector_context().set(batch)
        try:
            ws._gather(out, cache, seq, None, table, 64, 0, False, rows - window)
            ws._gather(out, cache, seq, counts, table, 64, rows - window)
            indices, lengths = ws._prepared_combine_selectors(
                topk_ids, starts, seq, counts, window, ratio, topk, rows, rows - window
            )
            assert indices.shape == (queries, topk + window) and lengths.shape == (queries,)
            return state.buffer if state.buffer is not None else out
        finally:
            ws._selector_context().reset(token)
            ws._scope.reset(scope)

    for layer in (1, 2):
        target = read_layer()
        assert target[0, 0, 0] == 7 and target[0, -1, 0] == layer
        assert swa_writes == [target.data_ptr()] * layer
        assert len(source.buffers) == int(kv_space)
        assert source.used == (out.nbytes if kv_space else 0)
        assert len(batch.chunks) == int(fits)
        assert batch.bytes == prior_bytes + (selector_bytes if fits else 0)
        assert sum(ref() is not None for ref in selectors) == (2 if fits else 0)
    assert calls == expected_calls
    assert len(selectors) == (2 if fits else 4)
    batch.chunks.clear()
    assert all(ref() is None for ref in selectors)

    if fits and kv_space:
        # Three index sources share the same KV source and chunk offsets. If
        # obsolete rows accumulate, the third pair cannot reuse its first read.
        ws._BUDGET = 2 * out.nbytes
        usage = []
        retired = []
        for index in (2, 3):
            retired.append(weakref.ref(target))
            batch = ws._SelectorBatch(None, f"index{index}", None, topk_ids, None, 2 * index - 2)
            target = read_layer()
            assert read_layer() is target
            usage.append((len(source.buffers), source.used))
        assert calls == ["sparse"] * 3
        assert usage == [(1, out.nbytes)] * 2
        assert all(ref() is None for ref in retired)
        assert len(swa_writes) == 6


def test_index_invalidation_releases_all_sparse_chunks_but_keeps_dense(monkeypatch, sparse_kv_dequant):
    def gather(out, *args):
        out.fill_(9)

    ws = _load_workspace(
        monkeypatch, sparse_kv_dequant, types.SimpleNamespace(dequantize_and_gather_k_cache=gather)
    )
    ws.can_defer_sparse_dequant = lambda *args: True
    ws.try_sparse_dequant_compressed = lambda *args: True
    source = ws._Source("kv", torch.empty(1), None)
    batch = ws._SelectorBatch(None, "index", None, None, None, 0)
    pages = types.SimpleNamespace(prepared_kv_source=source, prefill_selectors=batch)
    seq = torch.tensor([8], dtype=torch.int32)
    table = torch.tensor([[1]], dtype=torch.int32)
    state = ws._ChunkReads(source, (8,), 2)
    state.chunks = [(0, 1, 8, 8)] * 3
    scope = ws._scope.set(state)
    token = ws._selector_context().set(batch)
    try:
        # Different output sizes make the byte accounting independent of entry count.
        for rows in (8, 16, 24):
            out = torch.empty((1, rows, 512), dtype=torch.bfloat16)
            ws._gather(out, source.tensor, seq, None, table, 64, 0, False, 8)
            selector_id = object() if rows != 16 else None
            ws._flush_prepared_pending(state, table, seq, 1, selector_id)
            if rows == 16:
                dense = state.buffer
        assert len(source.buffers) == 3 and source.used == 48 * 1024
    finally:
        ws._selector_context().reset(token)
        ws._scope.reset(scope)

    # Even an ineligible new index layer invalidates the previous publication.
    layer = types.SimpleNamespace(is_index_source=True)
    for _ in range(2):
        assert ws._selector_batch(layer, None, pages, None, None, None, None, None) is None
        assert pages.prefill_selectors is None
        assert len(source.buffers) == 1 and source.used == dense.nbytes
        assert next(iter(source.buffers.values()))[0] is dense
        assert torch.all(dense == 9)


@pytest.fixture
def selector_reader(monkeypatch, sparse_kv_dequant):
    ns = types.SimpleNamespace
    combines = []

    def combine(topk_ids, starts, seq, counts, *args):
        # Same shape and storage offsets in both views, different SWA rows.
        combines.append(counts.item())
        return torch.cat((topk_ids, counts.view(1, 1)), dim=1), counts

    native = ns(__globals__={"combine_topk_swa_indices": combine})
    rocm = ns(DeepseekV41ROCMAiterMLAAttention=ns(_forward_prefill=native),
              DeepseekV41ROCMAiterSparseSWAMetadata=ns, rocm_sparse_attn_prefill=object())
    bridge = ns(_publication=ns(replacement=rocm.rocm_sparse_attn_prefill))
    monkeypatch.setitem(sys.modules, "hcu_adapter.bridges", ns(vllm_flashmla=bridge))
    monkeypatch.setitem(
        sys.modules, "vllm.models.deepseek_v41.common.ops.cache_utils",
        ns(combine_topk_swa_indices=combine),
    )
    ws = _load_workspace(monkeypatch, sparse_kv_dequant, rocm)
    ws._selector_device = lambda device: True
    context = object()
    ws.get_forward_context = lambda: context
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    q = torch.empty((1, 64, 512), dtype=torch.bfloat16)
    layer = ns(_use_aiter_sparse_mla=False, use_pcp=True, prefix="index",
               _index_source_prefix="index", topk_indices_buffer=torch.tensor([[1]]),
               is_index_source=True, layer_id=0)
    cache = torch.empty(1)
    source = ws._Source("kv", cache, context)
    pages = ns(prepared_kv_source=source)
    views = [ns(num_decodes=0, num_prefill_tokens=1, counts=torch.tensor([i])) for i in (2, 3)]

    def select(view):
        return ws._selector_batch(layer, ns(__func__=native), pages, q, cache, source, view, None)

    return ws, layer, pages, views, select, combines


@pytest.mark.parametrize(
    ("order", "sparse", "expected_selectors", "expected_gathers"),
    [
        ((0, 0, 0, 0), True, [2], 1),
        ((0, 1, 1, 1), True, [2, 3], 2),
        ((0, 1, 0, 0), True, [2, 3, 2], 3),
        ((0, 1, 1, 1), False, [2, 3], 1),
    ],
)
def test_prepared_kv_rebuilds_once_per_swa_view(
    selector_reader, order, sparse, expected_selectors, expected_gathers
):
    ws, layer, pages, views, select, combines = selector_reader
    source = pages.prepared_kv_source
    out, cache, seq, table = _make_dummy_inputs(8)
    starts = torch.tensor([0, 1])
    calls = []

    def dequant(target, *args):
        calls.append("sparse" if sparse else "dense")
        target[0, 1, 0] = 7
        return True

    def gather(target, cache, seq, counts, *args):
        if counts is None:
            dequant(target)
        else:
            target[0, counts.item(), 0] = 10 + layer.layer_id

    ws.rocm.dequantize_and_gather_k_cache = gather
    ws.can_defer_sparse_dequant = lambda *args: sparse
    ws.try_sparse_dequant_compressed = dequant
    for i, view in enumerate(order):
        layer.layer_id, layer.is_index_source = i, i == 0
        counts = views[view].counts
        state = ws._ChunkReads(source, (8,), 2)
        state.chunks = [(0, 1, 2, 8)]
        scope = ws._scope.set(state)
        token = ws._selector_context().set(select(views[view]))
        try:
            ws._gather(out, cache, seq, None, table, 64, 0, False, 2)
            ws._gather(out, cache, seq, counts, table, 64, 2)
            ids, lengths = ws._prepared_combine_selectors(
                layer.topk_indices_buffer, starts, seq, counts, 128, 2, 1, 8, 2
            )
            target = state.buffer if state.buffer is not None else out
            assert ids.tolist() == [[1, counts.item()]]
            assert lengths.item() == counts.item()
            assert target[0, ids[0], 0].tolist() == [7, 10 + i]
            assert len(source.buffers) == 1 and source.used == out.nbytes
        finally:
            ws._selector_context().reset(token)
            ws._scope.reset(scope)
    assert len(calls) == expected_gathers
    assert combines == expected_selectors


@pytest.mark.parametrize("change", ["context", "source", "topk", "stream", "order"])
def test_swa_view_change_requires_live_index_publication(selector_reader, monkeypatch, change):
    ws, layer, pages, views, select, _ = selector_reader
    assert select(views[0]) is not None
    layer.is_index_source = False
    layer.layer_id = 1
    if change == "context":
        ws.get_forward_context = object
    elif change == "source":
        layer._index_source_prefix = "other"
    elif change == "topk":
        layer.topk_indices_buffer = layer.topk_indices_buffer.clone()
    elif change == "stream":
        monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 2)
    else:
        layer.layer_id = 0
    assert select(views[1]) is None
    assert pages.prefill_selectors is None
    layer.layer_id = 2
    assert select(views[1]) is None


def _install_fake_lightop(
    monkeypatch,
    *,
    workspace_native,
    paged_native,
    get_workspace_native_exc: Exception | None = None,
):
    lightop_pkg = types.ModuleType('lightop')
    kvcache_pkg = types.ModuleType('lightop.kvcache')
    topk_mod = types.ModuleType('lightop.kvcache.topk_workspace')
    paged_mod = types.ModuleType('lightop.kvcache.dequantize_k_cache_paged')

    def sparse_wrapper(*args, **kwargs):
        return None

    def paged_wrapper(*args, **kwargs):
        return None

    def get_workspace_native():
        if get_workspace_native_exc is not None:
            raise get_workspace_native_exc
        return workspace_native

    topk_mod.dsv4_dequantize_sparse_topk_out = sparse_wrapper
    topk_mod._get_workspace_native = get_workspace_native
    paged_mod.dsv4_dequantize_k_cache_paged_out = paged_wrapper
    paged_mod.lightop_native = paged_native

    kvcache_pkg.topk_workspace = topk_mod
    kvcache_pkg.dequantize_k_cache_paged = paged_mod
    kvcache_pkg.dsv4_dequantize_sparse_topk_out = sparse_wrapper
    kvcache_pkg.dsv4_dequantize_k_cache_paged_out = paged_wrapper
    lightop_pkg.kvcache = kvcache_pkg

    monkeypatch.setitem(sys.modules, 'lightop', lightop_pkg)
    monkeypatch.setitem(sys.modules, 'lightop.kvcache', kvcache_pkg)
    monkeypatch.setitem(sys.modules, 'lightop.kvcache.topk_workspace', topk_mod)
    monkeypatch.setitem(sys.modules, 'lightop.kvcache.dequantize_k_cache_paged', paged_mod)
    return sparse_wrapper, paged_wrapper


def test_load_ops_returns_none_when_native_symbols_missing(monkeypatch, sparse_kv_dequant):
    sparse_wrapper, paged_wrapper = _install_fake_lightop(
        monkeypatch,
        workspace_native=types.SimpleNamespace(),  # Missing sparse native symbol
        paged_native=types.SimpleNamespace(
            dsv4_dequantize_k_cache_paged_out=lambda *a, **k: None
        ),
    )

    sparse_op, paged_op = sparse_kv_dequant._load_ops()
    assert sparse_op is None
    assert paged_op is paged_wrapper
    assert sparse_kv_dequant.sparse_dequant_enabled() is False
    assert sparse_kv_dequant.paged_dequant_enabled() is True

    sparse_kv_dequant._load_ops.cache_clear()
    sparse_wrapper, paged_wrapper = _install_fake_lightop(
        monkeypatch,
        workspace_native=types.SimpleNamespace(
            dsv4_dequantize_sparse_topk_out=lambda *a, **k: None
        ),
        paged_native=types.SimpleNamespace(),  # Missing paged native symbol
    )

    sparse_op, paged_op = sparse_kv_dequant._load_ops()
    assert sparse_op is sparse_wrapper
    assert paged_op is None
    assert sparse_kv_dequant.sparse_dequant_enabled() is True
    assert sparse_kv_dequant.paged_dequant_enabled() is False


def test_load_ops_handles_native_loader_exception(monkeypatch, sparse_kv_dequant):
    _, paged_wrapper = _install_fake_lightop(
        monkeypatch,
        workspace_native=None,
        paged_native=types.SimpleNamespace(
            dsv4_dequantize_k_cache_paged_out=lambda *a, **k: None
        ),
        get_workspace_native_exc=RuntimeError('broken native extension'),
    )

    sparse_op, paged_op = sparse_kv_dequant._load_ops()
    assert sparse_op is None
    assert paged_op is paged_wrapper
    assert sparse_kv_dequant.sparse_dequant_enabled() is False
    assert sparse_kv_dequant.paged_dequant_enabled() is True


def test_load_ops_returns_both_when_native_symbols_present(monkeypatch, sparse_kv_dequant):
    sparse_wrapper, paged_wrapper = _install_fake_lightop(
        monkeypatch,
        workspace_native=types.SimpleNamespace(
            dsv4_dequantize_sparse_topk_out=lambda *a, **k: None
        ),
        paged_native=types.SimpleNamespace(
            dsv4_dequantize_k_cache_paged_out=lambda *a, **k: None
        ),
    )

    sparse_op, paged_op = sparse_kv_dequant._load_ops()
    assert sparse_op is sparse_wrapper
    assert paged_op is paged_wrapper
    assert sparse_kv_dequant.sparse_dequant_enabled() is True
    assert sparse_kv_dequant.paged_dequant_enabled() is True
