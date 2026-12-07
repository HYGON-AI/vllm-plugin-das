# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def draft_cls(monkeypatch):
    from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

    monkeypatch.delattr(Qwen4ExpMTP, "get_top_tokens", raising=False)
    yield Qwen4ExpMTP
    if "get_top_tokens" in Qwen4ExpMTP.__dict__:
        del Qwen4ExpMTP.get_top_tokens


def activate(monkeypatch):
    from hcu_vllm_das import qwen4_qsa_activation
    from hcu_vllm_das.attention import qwen4_mtp_prefill, qwen4_qsa, qwen4_qsa_bf16
    from hcu_vllm_das.moe import qwen4_shared_activation, qwen4_softmax
    from vllm.platforms import current_platform

    calls = []
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.setattr(qwen4_qsa, "install", lambda: calls.append("qsa"))
    monkeypatch.setattr(qwen4_qsa_bf16, "install", lambda: calls.append("bf16"))
    monkeypatch.setattr(qwen4_mtp_prefill, "install", lambda: calls.append("mtp_prefill"))
    monkeypatch.setattr(
        qwen4_softmax, "install_qwen4_packed_dp_router", lambda: calls.append("router")
    )
    monkeypatch.setattr(
        qwen4_shared_activation, "install_qwen4_shared_activation",
        lambda: calls.append("shared_activation"),
    )
    spec = qwen4_qsa_activation.extension_spec()
    spec.activate(SimpleNamespace(vllm_version="0.33.0"))
    assert calls == ["qsa", "bf16", "router", "shared_activation", "mtp_prefill"]


def test_activates_only_amd_qwen4_draft_class_and_delegates(monkeypatch, draft_cls):
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM

    target_method = Qwen4ExpForCausalLM.__dict__.get("get_top_tokens")
    assert not hasattr(draft_cls, "get_top_tokens")
    activate(monkeypatch)
    assert Qwen4ExpForCausalLM.__dict__.get("get_top_tokens") is target_method

    hidden = torch.randn(3, 8)
    head = object()
    results = torch.tensor([765, 1, 248319], dtype=torch.int64)
    calls = []

    def top_tokens(lm_head, hidden_states):
        calls.append((lm_head, hidden_states))
        return results

    draft = SimpleNamespace(
        lm_head=head, logits_processor=SimpleNamespace(get_top_tokens=top_tokens)
    )
    for step in (0, 2):
        assert draft_cls.get_top_tokens(draft, hidden, spec_step_idx=step) is results
    assert len(calls) == 2
    assert all(lm_head is head and states is hidden for lm_head, states in calls)


def test_activation_preserves_an_existing_draft_method(monkeypatch, draft_cls):
    def existing(self, hidden_states, spec_step_idx=0):
        return None

    draft_cls.get_top_tokens = existing
    activate(monkeypatch)
    assert draft_cls.get_top_tokens is existing


@pytest.mark.parametrize(("vocab_size", "shard_size"), [(248320, 124160), (7, 4)])
def test_real_processor_matches_full_gather_with_padding_and_ties(
    monkeypatch, draft_cls, vocab_size, shard_size
):
    from vllm.model_executor.layers import logits_processor as core

    activate(monkeypatch)
    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.bfloat16))
    monkeypatch.setattr(core, "get_current_vllm_config", lambda: config)
    processor = core.LogitsProcessor(vocab_size)
    processor.use_all_gather = True

    # Columns yield a lower-ID tie within both ranks, a rank-1 winner
    # across BF16-rounded values, and a rank-0/rank-1 tie at the boundary.
    weights = torch.zeros(2, shard_size, 3, dtype=torch.bfloat16)
    weights[0, 0] = torch.tensor([7, 2, 0], dtype=torch.bfloat16)
    weights[0, 1] = torch.tensor([7, 0, 0], dtype=torch.bfloat16)
    weights[0, -1, 2] = 4
    weights[1, 0] = torch.tensor([7, 2.015625, 4], dtype=torch.bfloat16)
    weights[1, 1, 1] = 2.015625
    padding = 2 * shard_size - vocab_size
    if padding:
        weights[1, -padding:] = 100
    hidden = torch.eye(3, dtype=torch.bfloat16)
    logits = [F.linear(hidden, rank_weight) for rank_weight in weights]
    full = torch.cat(logits, dim=-1)[..., :vocab_size]
    expected = torch.tensor([0, shard_size, shard_size - 1], dtype=torch.int64)
    assert torch.equal(full.argmax(dim=-1), expected)

    pairs = []
    for rank, rank_logits in enumerate(logits):
        valid = rank_logits[..., : shard_size - (padding if rank else 0)]
        values, indices = valid.max(dim=-1)
        pairs.append(
            torch.stack((values.float(), (indices + rank * shard_size).float()), -1)
        )

    for rank in (0, 1):
        calls = []

        def linear(lm_head, hidden_states, bias=None, *, calls=calls):
            calls.append((lm_head, hidden_states, bias))
            return F.linear(hidden_states, lm_head.weight, bias)

        def all_gather(tensor, dim=-1, *, rank=rank):
            assert dim == -1
            if tensor.dtype == torch.bfloat16:
                assert torch.equal(tensor, logits[rank])
                return torch.cat(logits, dim=-1)
            assert tensor.dtype == torch.float32
            assert tensor.shape == (3, 2)
            assert torch.equal(tensor, pairs[rank])
            return torch.cat(pairs, dim=-1)

        head = SimpleNamespace(
            weight=weights[rank],
            tp_size=2,
            shard_indices=SimpleNamespace(
                org_vocab_start_index=rank * shard_size,
                num_org_vocab_padding=padding if rank else 0,
            ),
            quant_method=SimpleNamespace(apply=linear),
        )
        monkeypatch.setattr(core, "tensor_model_parallel_all_gather", all_gather)
        draft = SimpleNamespace(lm_head=head, logits_processor=processor)
        full_result = processor(head, hidden)
        local_result = draft_cls.get_top_tokens(draft, hidden)
        assert torch.equal(full_result, full)
        assert local_result.dtype == torch.int64
        assert torch.equal(local_result, expected)
        assert len(calls) == 2
        assert all(
            call[0] is head and call[1] is hidden and call[2] is None for call in calls
        )
