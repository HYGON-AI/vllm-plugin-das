# SPDX-License-Identifier: Apache-2.0
"""Routing tests for opt-in QSA decode batching. No model weights needed."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.forward_context import override_forward_context

from hcu_vllm_das.attention import qwen4_qsa as provider


@pytest.mark.parametrize("mode,normal,stable", [
    ("off", False, False), ("normal", True, False), ("stable", False, False),
    ("both", False, False), ("unknown", False, False), (None, False, False),
])
def test_opt_in_and_overrides(monkeypatch, mode, normal, stable):
    monkeypatch.delenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_DECODE_UNCHUNK", raising=False)
    monkeypatch.delenv("DAS_QWEN4_G8_READER", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if mode is not None:
        monkeypatch.setenv("VLLM_HCU_QSA_DECODE_UNCHUNK", mode)
    assert provider._unchunk_decode_enabled(False) is normal
    assert provider._unchunk_decode_enabled(True) is stable
    monkeypatch.setenv("DAS_QWEN4_G8_READER", "custom")
    assert not provider._unchunk_decode_enabled(False)
    monkeypatch.delenv("DAS_QWEN4_G8_READER")
    monkeypatch.setenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", "24")
    assert not provider._unchunk_decode_enabled(False)
    assert provider._unchunk_decode_enabled(True) is stable
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not provider._unchunk_decode_enabled(False)
    assert not provider._unchunk_decode_enabled(True)


@pytest.fixture
def route(monkeypatch):
    attention = provider.qsa.Qwen4ExpQSAAttention
    impl = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    for cls, field in [
        (attention, "__init__"), (impl, "forward_qsa"), (impl, "do_kv_cache_update"),
        (provider.QSAIndexer, "_fused_prepare"), (provider.QSAIndexer, "_select"),
    ]:
        monkeypatch.setattr(cls, field, getattr(cls, field))
    monkeypatch.setattr(provider.qwen4_graph_dispatch, "install", Mock())
    monkeypatch.delenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_PAD_G12", raising=False)
    provider.install()

    def run(n=96, stable=False, enabled=True, phase="decode", max_query=4,
            heads=16, pagesize=2144, dtype="fp8_e5m2", width=2051, custom=None):
        sent = []
        def vendor(q, *args, out, **kwargs):
            sent.append(q.shape[0])
            out.copy_(q)
        def metadata():
            raw = NS(num_actual_tokens=n, num_decode_tokens=n, num_prefill_tokens=0,
                     num_prefills=0, decode_query_len=4, _hcu_qsa_decode_only=True)
            cmp = NS(**vars(raw))
            if phase == "prompt_tail":
                raw._hcu_qsa_decode_only = False
            elif phase == "mixed":
                raw.num_prefill_tokens, raw.num_decode_tokens = 4, n - 4
            elif phase == "prefill":
                raw.num_prefill_tokens, raw.num_decode_tokens = n, 0
            elif phase == "compressed_mixed":
                cmp.num_prefills = 1
            elif phase == "missing":
                return None
            elif phase == "missing_key":
                raise KeyError("raw")
            elif phase == "unknown":
                return NS(), NS()
            elif phase == "wrong_length":
                raw.num_actual_tokens -= 1
            elif phase == "decode_one":
                raw.decode_query_len = 1
            elif phase == "forbid":
                pytest.fail("should not read side metadata")
            return raw, cmp
        obj = NS(head_size=256, alibi_slopes=None, sinks=None, sliding_window=(-1, -1),
                 kv_cache_dtype=dtype, _hcu_qsa_reader=vendor, _stable_prefix=stable,
                 _hcu_unchunk_decode=enabled, _hcu_g8_reader=custom)
        layer = NS(topk_indices_buffer=torch.empty(n, width, dtype=torch.int32),
                   _k_scale=None, _v_scale=None, indexer=NS(_metadata=metadata))
        q = torch.ones(n, heads, 256, dtype=torch.bfloat16)
        out = torch.empty(n+2, heads, 256, dtype=q.dtype)
        kv = torch.empty(1, heads//8, pagesize, 512, dtype=torch.uint8)
        meta = NS(num_actual_tokens=n, max_query_len=max_query, max_seq_len=60000,
                  block_table=None)
        with override_forward_context(None if phase == "no_context" else NS()):
            result = impl.forward_qsa(obj, layer, q, None, None, kv, meta, out,
                                      torch.arange(n))
        assert result is out
        if custom is None:
            assert torch.equal(out[:n], q) and not out[n:].count_nonzero()
        return sent
    return run


@pytest.mark.parametrize("stable,step,limit", [(False, 40, 128), (True, 64, 256)])
def test_decode_boundary_and_fallback(route, stable, step, limit):
    assert route(step, stable, phase="forbid") == [step]
    assert route(step+4, stable) == ([64, 4] if stable else [step+4])
    assert route(limit, stable) == ([64] * 4 if stable else [limit])
    assert route(limit+4, stable, phase="forbid") == (
        [64, 64, 64, 64, 4] if stable else [132]
    )
    baseline = [64, 32] if stable else [40, 40, 16]
    assert route(stable=stable, enabled=False, phase="forbid") == baseline
    for phase in ("prefill", "prompt_tail", "mixed", "compressed_mixed", "unknown", "missing",
                  "missing_key", "no_context", "wrong_length", "decode_one"):
        assert route(stable=stable, phase=phase) == baseline
    for options in (dict(heads=8), dict(pagesize=128), dict(max_query=1), dict(width=2048)):
        assert route(stable=stable, phase="forbid", **options) == baseline
    assert route(stable=stable, dtype="fp8_e4m3", phase="forbid") == [96]
    assert route(n=0, stable=stable, phase="forbid") == []


def test_explicit_chunk_and_g8_have_priority(route, monkeypatch):
    from hcu_vllm_das.attention import qwen4_g8_reader

    monkeypatch.setenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", "24")
    assert route(phase="forbid") == [24]*4
    monkeypatch.setenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", "0")
    assert route(phase="forbid") == [96]
    monkeypatch.delenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS")
    dispatch = Mock(return_value=False)
    monkeypatch.setattr(qwen4_g8_reader, "dispatch", dispatch)
    assert route(phase="forbid", custom=object()) == [40, 40, 16]
    dispatch.return_value = True
    assert route(phase="forbid", custom=object()) == []
    assert dispatch.call_count == 2


def test_pre_mask_phase_stays_with_batch(monkeypatch):
    import numpy as np
    from vllm.models.qwen4_exp.common.qsa_cache import QSAForwardMetadata
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    def prepare(self, input_batch):
        return {"side": object.__new__(QSAForwardMetadata), "other": NS()}

    monkeypatch.setattr(MambaHybridModelState, "prepare_attn", prepare)
    provider.qwen4_graph_dispatch.install_decode_phase()
    wrapped = MambaHybridModelState.prepare_attn
    provider.qwen4_graph_dispatch.install_decode_phase()
    assert MambaHybridModelState.prepare_attn is wrapped
    batch = NS(num_reqs=2, is_prefilling_np=np.array([False, False, True]))
    first = wrapped(None, batch)
    assert first["side"]._hcu_qsa_decode_only and not vars(first["other"])
    batch.is_prefilling_np[1] = True
    assert not wrapped(None, batch)["side"]._hcu_qsa_decode_only
    batch.is_prefilling_np = None
    assert not wrapped(None, batch)["side"]._hcu_qsa_decode_only
    assert first["side"]._hcu_qsa_decode_only
