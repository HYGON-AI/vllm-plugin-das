# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def draft_cls(monkeypatch):
    from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

    monkeypatch.delattr(Qwen4ExpMTP, "get_top_tokens", raising=False)
    monkeypatch.delattr(Qwen4ExpMTP, "is_unused_checkpoint_weight", raising=False)
    yield Qwen4ExpMTP
    if "get_top_tokens" in Qwen4ExpMTP.__dict__:
        del Qwen4ExpMTP.get_top_tokens
    if "is_unused_checkpoint_weight" in Qwen4ExpMTP.__dict__:
        del Qwen4ExpMTP.is_unused_checkpoint_weight


def activate(monkeypatch):
    from hcu_vllm_das import qwen4_gdn_replay, qwen4_qsa_activation
    from hcu_vllm_das.attention import qwen4_qsa, qwen4_qsa_bf16
    from hcu_vllm_das.moe import qwen4_softmax
    from vllm.platforms import current_platform

    calls = []
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.setattr(qwen4_gdn_replay, "install", lambda: calls.append("legacy_replay"))
    monkeypatch.setattr(qwen4_qsa, "install", lambda: calls.append("qsa"))
    monkeypatch.setattr(qwen4_qsa_bf16, "install", lambda: calls.append("bf16"))
    monkeypatch.setattr(
        qwen4_softmax, "install_qwen4_packed_dp_router", lambda: calls.append("router")
    )
    spec = qwen4_qsa_activation.extension_spec()
    spec.activate(SimpleNamespace(vllm_version="0.36.0"))
    assert calls == ["qsa", "bf16", "router"]


def test_activates_only_hcu_qwen4_draft_class_and_delegates(monkeypatch, draft_cls):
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


def test_draft_shards_match_core_weight_loader(monkeypatch, draft_cls, tmp_path):
    from safetensors.torch import save_file
    from vllm.model_executor.model_loader.weight_utils import filter_safetensors_files_by_weight_name
    from vllm.models.qwen4_exp.amd import mtp

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    activate(monkeypatch)
    draft = draft_cls.__new__(draft_cls)
    unused = draft.is_unused_checkpoint_weight
    shards = (
        ("model.layers.0.mlp.gate.weight", "model.language_model.embed_tokens.weight"),
        ("mtp.shared_head.head.weight", "model.lm_head.weight", "lm_head.weight"),
        ("model.mtp.layers.0.norm.weight", "model.layers.2.mlp.gate.weight"),
        ("language_model.mtp.fc_hidden.weight_scale",),
        ("model.language_model.mtp.layers.0.self_attn.k_proj.weight",),
        ("mtp.fc_embedding.weight",),
    )
    files = []
    for i, keys in enumerate(shards):
        files.append(str(tmp_path / f"{i}.safetensors"))
        save_file({k: torch.ones(1) for k in keys}, files[-1])

    # Keep the real draft loader's remapping and intercept its final assignment.
    class Recorder:
        def __init__(self, model, **kwargs):
            assert model is draft

        def load_weights(self, weights, *, mapper):
            return {original for _, original in weights}

    monkeypatch.setattr(mtp, "AutoWeightsLoader", Recorder)
    names = [name for keys in shards for name in keys]
    accepted = draft.load_weights((k, k) for k in names)
    assert accepted == {k for k in names if not unused(k)}
    assert filter_safetensors_files_by_weight_name(files, unused) == files[2:]
    assert filter_safetensors_files_by_weight_name(files[:2], unused) == files[:2]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert filter_safetensors_files_by_weight_name(files, unused) == files


def test_preserve_official_draft_filter_and_global_disable(monkeypatch, draft_cls):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    activate(monkeypatch)
    assert not hasattr(draft_cls, "is_unused_checkpoint_weight")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    def original(self, name):
        return False

    draft_cls.is_unused_checkpoint_weight = original
    activate(monkeypatch)
    assert draft_cls.is_unused_checkpoint_weight is original


def test_no_filter_without_core_remapping(monkeypatch, draft_cls):
    from vllm.models.qwen4_exp.amd import mtp

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delattr(mtp, "_remap_mtp_weight_name")
    activate(monkeypatch)
    assert not hasattr(draft_cls, "is_unused_checkpoint_weight")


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
