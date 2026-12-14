# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DSV4.1 sparse KV dequantization small-Q padding and op loading."""
from __future__ import annotations

import runpy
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
    # Both gather callers import functions from this module by its qualified name.
    monkeypatch.setitem(sys.modules, sparse_kv_dequant.__name__, sparse_kv_dequant)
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
    monkeypatch.setitem(
        sys.modules, "vllm.models.deepseek_v41.amd", types.SimpleNamespace(rocm=fake_rocm)
    )
    monkeypatch.setattr(
        sparse_kv_dequant, "_build_full_ids",
        allocation("full_ids", sparse_kv_dequant._build_full_ids),
    )
    if backend == "paged":
        from hcu_vllm_das import adapter_api
        from hcu_vllm_das.dsv41 import kv_gather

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
        monkeypatch.setitem(
            sys.modules, "vllm.forward_context",
            types.SimpleNamespace(get_forward_context=lambda: None),
        )
        prefill = runpy.run_module(
            "hcu_vllm_das.dsv41.prefill_workspace",
            run_name="hcu_vllm_das.dsv41._oom_test_prefill_workspace",
        )
        monkeypatch.setattr(sparse_kv_dequant, "sparse_min_rows", lambda: 1)
        monkeypatch.setattr(torch, "empty", allocation("padded_indices", torch.empty))
        monkeypatch.setattr(torch, "zeros", allocation("padded_lens", torch.zeros))
        if failure == "native_workspace":
            def fail_sparse_op(*args, **kwargs):
                assert len(temporaries) == 3
                assert all(ref() is not None for ref in temporaries)
                raise torch.OutOfMemoryError("injected native workspace OOM")

            monkeypatch.setattr(sparse_kv_dequant, "_load_ops", lambda: (fail_sparse_op, None))
        source = types.SimpleNamespace(used=prefill["_BUDGET"], buffers={})
        state = types.SimpleNamespace(
            source=source, buffer=None, pending_swa=None,
            pending_compressed=(out, cache, seq_lens, block_table, 64, total_rows, "key"),
        )
        prefill["_flush_prepared_pending"](state, indices, lengths, 2)

    assert calls == []
    assert torch.all(out == 3)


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
