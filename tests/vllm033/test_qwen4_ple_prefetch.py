# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit tests for Qwen4Exp PLE async prefetch stream extension (vLLM 0.33)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from hcu_vllm_das import qwen4_ple_prefetch as mod


def test_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(mod.ENV_VAR, raising=False)
    assert mod.ple_prefetch_enabled() is False

    for val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(mod.ENV_VAR, val)
        assert mod.ple_prefetch_enabled() is True

    for val in ("0", "false", "no", ""):
        monkeypatch.setenv(mod.ENV_VAR, val)
        assert mod.ple_prefetch_enabled() is False


def test_bind_model_ple_chain_links_only_prefetchable_layers() -> None:
    n0 = SimpleNamespace(
        layer_name="l0", ngram_embedding=SimpleNamespace(supports_prefetch=True)
    )
    n1 = SimpleNamespace(
        layer_name="l1", ngram_embedding=SimpleNamespace(supports_prefetch=False)
    )
    n2 = SimpleNamespace(
        layer_name="l2", ngram_embedding=SimpleNamespace(supports_prefetch=True)
    )
    model = SimpleNamespace(
        start_layer=0,
        end_layer=4,
        layers=[
            SimpleNamespace(ple=None),
            SimpleNamespace(ple=SimpleNamespace(ple_embedding=n0)),
            SimpleNamespace(ple=SimpleNamespace(ple_embedding=n1)),
            SimpleNamespace(ple=SimpleNamespace(ple_embedding=n2)),
        ],
    )
    chain = mod._bind_model_ple_chain(model)
    assert chain == (n0, n2)
    assert model._hcu_first_local_ple is n0
    assert n0._hcu_prefetch_successor is n2
    assert n2._hcu_prefetch_successor is None


def test_cudagraph_wrapper_joins_before_and_after_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FakeMode:
        NONE = 0
        FULL = 1

    class FakeWrapper:
        def __init__(self):
            self.runtime_mode = FakeMode.FULL
            self.concrete_cudagraph_entries = {}
            self.runnable = lambda x: (events.append("runnable"), x + 1)[1]

        def __call__(self, x):
            events.append("capture_begin")
            out = self.runnable(x)
            events.append("capture_end")
            return out

    fake_cg_mod = SimpleNamespace(
        CUDAGraphMode=FakeMode,
        CUDAGraphWrapper=FakeWrapper,
        is_forward_context_available=lambda: True,
        get_forward_context=lambda: SimpleNamespace(
            cudagraph_runtime_mode=FakeMode.FULL,
            batch_descriptor=("bs", 4),
        ),
    )
    monkeypatch.setattr(
        mod, "join_pending_prefetches", lambda: events.append("join")
    )

    assert mod._patch_cudagraph_wrapper(fake_cg_mod) is True
    # Idempotent
    assert mod._patch_cudagraph_wrapper(fake_cg_mod) is False

    w = FakeWrapper()
    orig_runnable = w.runnable
    assert w(5) == 6
    assert w.runnable is orig_runnable
    assert events == ["join", "capture_begin", "runnable", "join", "capture_end"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/HCU")
def test_gpu_prefetch_and_finalize_matches_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    vocab, heads, head_dim = 64, 4, 8
    table = torch.randint(-127, 127, (vocab, head_dim), dtype=torch.int8, device=device)

    class FakeMethod:
        def lookup_dtype(self, emb):
            return torch.int8

    class FakeEmbedding:
        supports_prefetch = True
        etp_data_parallel_size = 1
        reduce_results = False
        embedding_method = FakeMethod()
        _uva_weight = table
        _prefetch_rows = 16

        def _get_dp_gather_slot(self, n):
            return n, 0

        def _gather_dp_ids(self, ids, slot_size):
            return ids

        def _lookup(self, ids, output=None):
            res = table[ids]
            if output is not None:
                output.copy_(res)
                return output
            return res

        def _select_embeddings(self, emb, n, offset):
            return emb[offset : offset + n]

        def sync_lookup(self, ids):
            return self._lookup(ids)

    class _FakeNgram:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_emb = FakeEmbedding()
    ngram = _FakeNgram(
        layer_name="test.ple",
        ngram_embedding=fake_emb,
        ngram_heads=heads,
        head_dim=head_dim,
        embedding_dim=heads * head_dim,
        max_total_tokens=16,
        layer_multipliers=None,
        ngram_heads_vocab_sizes=None,
        ngram_heads_offsets=None,
        eos_token_id=0,
        heads_per_ngram=1,
    )

    def fake_ple_ngram_ids(*, input_ids, output, **kwargs):
        base = input_ids.reshape(-1, 1).to(torch.int64)
        offs = torch.arange(heads, device=input_ids.device, dtype=torch.int64).unsqueeze(0)
        output.copy_((base + offs) % vocab)

    from importlib import import_module

    from hcu_vllm_das.mamba_prefill_checkpoint import PLE_TARGET_MODULE

    ple_mod = import_module(PLE_TARGET_MODULE)

    monkeypatch.setattr(ple_mod, "ple_ngram_ids", fake_ple_ngram_ids)

    input_ids = torch.tensor([1, 5, 10, 20, 33], dtype=torch.int64, device=device)
    qsl = torch.tensor([0, 5], dtype=torch.int32, device=device)
    ctx = torch.zeros((1, 2), dtype=torch.int64, device=device)

    # Async prefetch + finalize
    mod._start_prefetch_impl(ngram, input_ids, qsl, ctx)
    assert ngram._hcu_prefetch_pending is True
    out_async = torch.empty((5, heads * head_dim), dtype=torch.int8, device=device)
    mod._finalize_prefetch_impl(ngram, input_ids, qsl, ctx, out_async)
    assert ngram._hcu_prefetch_pending is False

    # Fallback sync path (when prefetch wasn't fired)
    out_sync = torch.empty((5, heads * head_dim), dtype=torch.int8, device=device)
    mod._finalize_prefetch_impl(ngram, input_ids, qsl, ctx, out_sync)

    torch.cuda.synchronize()
    assert torch.equal(out_async, out_sync)

    # Verify ROCm CUDA graph capture + replay with explicit event fork/join
    out_graph = torch.empty((5, heads * head_dim), dtype=torch.int8, device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod._start_prefetch_impl(ngram, input_ids, qsl, ctx)
        mod._finalize_prefetch_impl(ngram, input_ids, qsl, ctx, out_graph)
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_sync)
