# SPDX-License-Identifier: Apache-2.0
"""Profile the real gather layout rather than an obsolete packed copy."""
from __future__ import annotations

import ast
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "vllm_hcu/v1/attention/ops/rocm_aiter_mla_sparse.py"


def _load_contract(*, rocm=True, gfx938=True, logits_mb=1, max_seqs=16, pcp=1, dcp=1, speculative=7):
    names = {"_indexer_prefill_profile_tokens", "_indexer_prefill_k_dtype", "_allocate_indexer_prefill_k",
             "rocm_aiter_sparse_attn_indexer_fake",
             "rocm_aiter_sparse_attn_indexer_native"}
    tree = ast.parse(SOURCE.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = {"torch": torch, "LayerNameType": str,
                 "envs": SimpleNamespace(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=logits_mb),
                 "current_platform": SimpleNamespace(is_rocm=lambda: rocm,
                     fp8_dtype=lambda: torch.float8_e4m3fn),
                 "on_gfx938": lambda: gfx938,
                 "get_current_vllm_config": lambda: SimpleNamespace(
                     parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp,
                         decode_context_parallel_size=dcp),
                     scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
                     num_speculative_tokens=speculative)}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    namespace["config"] = namespace["get_current_vllm_config"]()
    return SimpleNamespace(**namespace)


class AllocationRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.allocations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        # Capture all new storages, including an accidental clone/contiguous.
        tensors = [result] if isinstance(result, torch.Tensor) else result
        if isinstance(tensors, (list, tuple)):
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor):
                    self.allocations.append(tensor)
        return result


@pytest.mark.parametrize("rocm,gfx938,k_dtype,k_missing", [
    (True, True, torch.bfloat16, False),
    (True, True, torch.bfloat16, True),
    (True, False, torch.bfloat16, False),
    (True, False, torch.bfloat16, True),
    (False, False, torch.bfloat16, False),
])
def test_profile_peak_matches_gather_plus_logits_and_topk(
    rocm, gfx938, k_dtype, k_missing,
):
    impl = _load_contract(rocm=rocm, gfx938=gfx938)
    rows, tokens, dim, topk = 13, 4096, 128, 1024
    hidden = torch.empty(rows, 4)
    cache = torch.empty(0, dtype=k_dtype)
    k = None if k_missing else torch.empty(rows, dim, dtype=k_dtype)
    indices = torch.empty(rows, topk, dtype=torch.int32)
    with AllocationRecorder() as recorder:
        result = impl.rocm_aiter_sparse_attn_indexer_fake(
            hidden, "layer", cache, hidden, k, hidden, 128, "ue8m0",
            topk, dim, 1048576, tokens, indices,
        )
    assert result is indices
    key_bytes = 1 if not rocm or gfx938 else 2
    expected = tokens * (dim * key_bytes + 4) + 1024**2 + rows * topk * 4
    storage = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
               for t in recorder.allocations}
    assert sum(storage.values()) == expected
    assert len(storage) == 4
    unique = {t.untyped_storage().data_ptr(): t for t in recorder.allocations}
    keys, scales = list(unique.values())[:2]
    assert keys.shape == (tokens, dim)
    assert scales.shape == (tokens, 4)
    assert keys.is_contiguous() and scales.is_contiguous()
    assert keys.dtype == (torch.float8_e4m3fn if key_bytes == 1 else k_dtype)


def test_real_gather_and_profile_share_allocation_contract():
    tree = ast.parse(SOURCE.read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("rocm_aiter_sparse_attn_indexer_fake",
                 "rocm_aiter_sparse_attn_indexer_native"):
        calls = [n for n in ast.walk(functions[name]) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)]
        assert sum(n.func.id == "_allocate_indexer_prefill_k" for n in calls) == 1
        assert sum(n.func.id == "_indexer_prefill_k_dtype" for n in calls) == 1


def test_full_context_accounting_includes_logits_headroom():
    tokens = 40 * 1048576
    legacy = 2 * tokens * (128 + 4)
    fixed = tokens * (128 + 4) + 512 * 1024**2
    assert (legacy - fixed) / 1024**3 == 4.65625


@pytest.mark.parametrize("empty_first", [False, True])
def test_prefill_chunks_do_not_overlap_logit_lifetimes(monkeypatch, empty_first):
    """The next scorer must never see a live previous chunk output."""
    impl = _load_contract()
    native = impl.rocm_aiter_sparse_attn_indexer_native
    chunks = [SimpleNamespace(token_start=i * 2, token_end=(i + 1) * 2,
                  total_seq_lens=64, local_total_seq_lens=0 if i == 0 and empty_first else 64,
                  block_table=None, cu_seq_lens=None, cu_seqlen_ks=torch.zeros(2),
                  cu_seqlen_ke=torch.full((2,), 64)) for i in range(2)]
    metadata = SimpleNamespace(num_decodes=0, num_prefills=1, num_decode_tokens=0,
                  num_kv_actual_tokens=4, slot_mapping=torch.arange(4),
                  prefill=SimpleNamespace(chunks=chunks))
    previous = []
    gathers = []

    def scorer(q, kv, weights, starts, ends):
        assert all(ref() is None for ref in previous), "previous logits still live"
        output = torch.ones(q.shape[0], 64)
        previous.append(weakref.ref(output))
        return output

    def select(logits, starts, ends, indices, k):
        indices.fill_(0)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(_custom_ops=SimpleNamespace(
        cp_gather_indexer_k_quant_cache=lambda *a: gathers.append(True))))
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", SimpleNamespace(
        _resolve_layer_name=lambda name: name))
    monkeypatch.setitem(sys.modules,
        "vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_pcp", SimpleNamespace(
            current_pcp_batch=lambda: None, local_queries_enabled=lambda _: False))
    native.__globals__.update({
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={"layer": metadata}),
        "DeepseekV32IndexerMetadata": SimpleNamespace,
        "_indexer_kcache_layout_normal": lambda: False,
        "_indexer_cache_as_hipc_view": lambda cache: cache,
        "rocm_fp8_mqa_logits": scorer,
        "_use_lightop_sparse_mla_topk": lambda: True,
        "_lightop_topk_indices_prefill": select,
    })
    hidden = torch.empty(4, 1)
    indices = torch.empty(4, 8, dtype=torch.int32)
    result = native(hidden, "layer", torch.empty(0, dtype=torch.uint8), hidden,
                    None, hidden, 128, "ue8m0", 8, 128, 1048576, 64, indices,
                    skip_k_cache_insert=True)
    assert result is indices
    assert len(gathers) == (1 if empty_first else 2)
    assert len(previous) == (1 if empty_first else 2)
    assert all(ref() is None for ref in previous)
    assert torch.equal(indices[:2], torch.full_like(indices[:2], -1 if empty_first else 0))
    assert not indices[2:].any()


@pytest.mark.parametrize("max_seqs", [1, 8, 16, 40, 64])
@pytest.mark.parametrize("max_len", [127, 1025, 131072, 1048576])
@pytest.mark.parametrize("speculative", [0, 7])
def test_profile_request_bound_includes_lookahead_and_rounding(max_seqs, max_len, speculative):
    impl = _load_contract(max_seqs=max_seqs, speculative=speculative)
    original = 40 * max_len
    result = impl._indexer_prefill_profile_tokens(impl.config, original, max_len)
    expected = min(original, max_seqs * ((max_len + speculative + 127) // 128 * 128))
    assert result == expected
    assert result <= original
    if expected != original:
        assert result >= max_seqs * (max_len + speculative)


@pytest.mark.parametrize("pcp,dcp", [(2, 1), (1, 2), (2, 2)])
def test_profile_request_bound_preserves_context_parallel_budget(pcp, dcp):
    impl = _load_contract(pcp=pcp, dcp=dcp)
    assert impl._indexer_prefill_profile_tokens(impl.config, 40 * 1048576, 1048576) == 40 * 1048576


def test_fake_allocator_uses_request_bound_without_changing_runtime_contract():
    impl = _load_contract(max_seqs=2, speculative=7)
    hidden = torch.empty(8, 4)
    cache = torch.empty(0, dtype=torch.uint8)
    indices = torch.empty(8, 2048, dtype=torch.int32)
    with AllocationRecorder() as recorder:
        result = impl.rocm_aiter_sparse_attn_indexer_fake(
            hidden, "layer", cache, hidden, None, hidden, 128, "ue8m0",
            2048, 128, 128,
            impl._indexer_prefill_profile_tokens(impl.config, 4096, 128), indices)
    assert result is indices
    storage = {t.untyped_storage().data_ptr(): t for t in recorder.allocations}
    values = list(storage.values())
    assert values[0].shape == (512, 128)
    assert values[1].shape == (512, 4)
    assert sum(t.untyped_storage().nbytes() for t in values) == 512 * 132 + 1024**2 + 8 * 2048 * 4
    # Real prefill allocates from the real metadata, not the profiling bound.
    tree = ast.parse(SOURCE.read_text())
    native = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "rocm_aiter_sparse_attn_indexer_native")
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "_indexer_prefill_profile_tokens" for n in ast.walk(native))


def test_native_dummy_forward_needs_no_current_config(monkeypatch):
    """Match Worker.determine_available_memory's metadata-free forward."""
    impl = _load_contract(max_seqs=2, speculative=7)
    native = impl.rocm_aiter_sparse_attn_indexer_native
    def no_current_config():
        raise AssertionError("Current vLLM config is not set")
    native.__globals__["get_current_vllm_config"] = no_current_config
    native.__globals__["get_forward_context"] = lambda: SimpleNamespace(attn_metadata=None)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(_custom_ops=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", SimpleNamespace(
        _resolve_layer_name=lambda name: name))
    hidden = torch.empty(8, 4)
    indices = torch.empty(8, 2048, dtype=torch.int32)
    # Bound configuration is resolved by KimiK31Indexer.__init__, not forward.
    rows = impl._indexer_prefill_profile_tokens(impl.config, 4096, 128)
    cache = torch.empty(0, dtype=torch.uint8)
    with AllocationRecorder() as recorder:
        result = native(hidden, "layer", cache,
                        hidden, None, hidden, 128, "ue8m0", 2048, 128, 128,
                        rows, indices, skip_k_cache_insert=True)
    assert result is indices
    assert recorder.allocations[0].shape == (512, 128)


def test_kimi_constructor_passes_explicit_config_bound_to_indexer():
    source = (REPO / "vllm_hcu/models/kimi_k31.py").read_text()
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name)
             and node.func.id == "_indexer_prefill_profile_tokens"]
    assert len(calls) == 1
    assert isinstance(calls[0].args[0], ast.Name)
    assert calls[0].args[0].id == "vllm_config"
    fake_tree = ast.parse(SOURCE.read_text())
    fake = next(n for n in fake_tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "rocm_aiter_sparse_attn_indexer_fake")
    assert not any(isinstance(n, ast.Name) and n.id == "get_current_vllm_config"
                   for n in ast.walk(fake))
