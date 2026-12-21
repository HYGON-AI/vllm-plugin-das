from types import SimpleNamespace

import pytest
import torch

from test_flash_attention import AttentionType, load_flash_attention, make_impl


def test_backend_admits_encoder_only_without_relaxing_special_cases(monkeypatch):
    backend = load_flash_attention(monkeypatch).HcuFlashAttentionBackend
    assert backend.supports_attn_type(AttentionType.ENCODER_ONLY)
    assert backend.supports_attn_type("encoder")
    assert backend.supports_attn_type("decoder")
    assert not backend.supports_attn_type("encoder_decoder")
    assert not backend.supports_non_causal()
    assert backend.supports_combination(
        128, torch.bfloat16, "auto", 64, False, False, False, False, None
    ) is None


@pytest.mark.parametrize("kind", [AttentionType.ENCODER_ONLY, "encoder"])
def test_encoder_forward_is_bidirectional_varlen(monkeypatch, kind):
    candidate = load_flash_attention(monkeypatch)
    calls = []

    def vendor(**kwargs):
        calls.append(kwargs)
        kwargs["out"].copy_(kwargs["q"])
        return kwargs["out"]

    monkeypatch.setattr(candidate, "_vendor_varlen_func", lambda: vendor)
    instance = make_impl(candidate, attn_type=kind)
    query = torch.randn(5, 4, 64)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    output = torch.full_like(query, -99)
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        max_query_len=2,
        mm_prefix_query_range_tensor=None,
        rswa_prefix_lens=None,
        dcp_context_kv_lens=None,
    )
    instance.do_kv_cache_update(None, key, value, None, None)
    returned = instance.forward(None, query, key, value, None, metadata, output)
    assert returned is output
    assert torch.equal(output[:3], query[:3])
    assert torch.all(output[3:] == -99)
    assert calls[0]["causal"] is False
    assert torch.equal(calls[0]["cu_seqlens_q"], metadata.query_start_loc)
    assert torch.equal(calls[0]["cu_seqlens_k"], metadata.query_start_loc)
    metadata.num_actual_tokens = 0
    instance.forward(None, query, key, value, None, metadata, output)
    metadata.num_actual_tokens = 3
    with pytest.raises(ValueError, match="token count"):
        instance.forward(None, query, key[:2], value, None, metadata, output)
    metadata.rswa_prefix_lens = torch.zeros(2)
    with pytest.raises(NotImplementedError, match="metadata"):
        instance.forward(None, query, key, value, None, metadata, output)
    assert len(calls) == 1
