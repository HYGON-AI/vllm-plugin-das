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
@pytest.mark.parametrize("dtype", ["fp8_e5m2", "fp8_e4m3"])
def test_encoder_rejects_quantized_kv_before_dispatch(monkeypatch, kind, dtype):
    candidate = load_flash_attention(monkeypatch)
    with pytest.raises(NotImplementedError, match="quantized KV"):
        make_impl(candidate, attn_type=kind, kv_cache_dtype=dtype)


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


@pytest.mark.parametrize("result_kind", ["tensor", "tuple", "in_place"])
@pytest.mark.parametrize("tokens", [256, 257])
def test_encoder_copies_vendor_result_and_initializes_last_tile(
    monkeypatch, result_kind, tokens
):
    candidate = load_flash_attention(monkeypatch)
    instance = make_impl(candidate, attn_type="encoder_only")
    query = torch.randn(tokens + 2, 4, 64)
    key, value = torch.randn_like(query), torch.randn_like(query)
    live = tokens - 1
    key[live:] = value[live:] = float("nan")
    backing = torch.full((tokens + 2, 4, 128), -99.0)
    out = backing[:, :, ::2]
    offsets = torch.tensor([0, live - 1, live], dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=tokens, query_start_loc=offsets, max_query_len=live - 1,
        mm_prefix_query_range_tensor=None, rswa_prefix_lens=None,
        dcp_context_kv_lens=None,
    )

    def vendor(**kwargs):
        assert kwargs["cu_seqlens_k"] is offsets
        for name, src in (("k", key), ("v", value)):
            kv = kwargs[name]
            assert kv.shape[0] >= live - 1 + 256
            assert torch.equal(kv[:live], src[:live])
            assert torch.all(kv[live:] == 0)
        assert kwargs["out"].is_contiguous()
        result = kwargs["q"] + 1
        if result_kind == "in_place":
            kwargs["out"].copy_(result)
            return None
        return (result, None) if result_kind == "tuple" else result

    monkeypatch.setattr(candidate, "_vendor_varlen_func", lambda: vendor)
    assert instance.forward(None, query, key, value, None, metadata, out) is out
    assert torch.equal(out[:tokens], query[:tokens] + 1)
    assert torch.all(out[tokens:] == -99)
    assert torch.all(backing[:, :, 1::2] == -99)
    assert torch.isnan(value[live:]).all()
