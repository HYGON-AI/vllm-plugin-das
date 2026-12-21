from types import SimpleNamespace

import torch

from hcu_vllm_das.attention import flash_attn as candidate
from vllm.v1.attention.backend import AttentionType


def test_backend_admits_encoder_only_without_relaxing_special_cases():
    assert candidate.HcuFlashAttentionBackend.supports_attn_type(AttentionType.ENCODER_ONLY)
    assert candidate.HcuFlashAttentionBackend.supports_attn_type("encoder")
    assert candidate.HcuFlashAttentionBackend.supports_attn_type("decoder")
    assert not candidate.HcuFlashAttentionBackend.supports_attn_type("encoder_decoder")
    assert candidate.HcuFlashAttentionBackend.supports_non_causal()
    assert candidate.HcuFlashAttentionBackend.supports_combination(
        128, torch.bfloat16, "auto", 64, False, False, False, False, None
    ) is None


def test_encoder_forward_is_bidirectional_varlen(monkeypatch):
    calls = []

    def vendor(**kwargs):
        calls.append(kwargs)
        kwargs["out"].copy_(kwargs["q"])
        return kwargs["out"]

    monkeypatch.setattr(candidate, "_vendor_varlen_func", lambda: vendor)
    instance = candidate.HcuFlashAttentionImpl.__new__(candidate.HcuFlashAttentionImpl)
    instance.attn_type = AttentionType.ENCODER_ONLY
    instance.scale = 0.125
    instance.alibi_slopes = None
    instance.logits_soft_cap = 0.0
    instance.vllm_flash_attn_version = 2
    query = torch.randn(3, 2, 4)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    output = torch.empty_like(query)
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        max_query_len=2,
    )
    returned = instance.forward(None, query, key, value, None, metadata, output)
    assert returned is output
    assert torch.equal(output, query)
    assert calls[0]["causal"] is False
    assert torch.equal(calls[0]["cu_seqlens_q"], metadata.query_start_loc)
    assert torch.equal(calls[0]["cu_seqlens_k"], metadata.query_start_loc)
