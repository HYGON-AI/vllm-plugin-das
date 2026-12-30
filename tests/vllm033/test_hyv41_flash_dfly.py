# SPDX-License-Identifier: Apache-2.0
"""CPU reference checks for HY4 and HY4.1 speculative decoding."""
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hcu_vllm_das.models.hy_v4_flash import dfly, dfly_config, dfly_speculator


def bare(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


class Linear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x):
        return F.linear(x, self.weight), None


def test_anchor_block_and_parameterized_correction_slots():
    cfg = NS(dfly_block_size=8, dfly_sample_from_anchor=True,
             dfly_enable_logit_correction=True, dfly_logit_correction_num_slots=7)
    assert dfly_config.resolve_flash_width(cfg, None) == 7
    for k in (1, 2, 5, 7):
        assert dfly_config.resolve_flash_width(cfg, k) == k
    for k in (0, -1, 8, True, 1.5):
        with pytest.raises(ValueError):
            dfly_config.resolve_flash_width(cfg, k)
    cfg.dfly_block_size = 4
    assert dfly_config.resolve_flash_width(cfg, None) == 4
    with pytest.raises(ValueError, match="block size"):
        dfly_config.resolve_flash_width(cfg, 5)
    assert dfly_config.resolve_flash_width(NS(dfly_block_size=6), None) == 5
    with pytest.raises(ValueError, match="block size"):
        dfly_config.resolve_flash_width(NS(dfly_block_size=6), 6)


@pytest.mark.parametrize("bad", [
    dict(dfly_enable_hidden_correction=True),
    dict(dfly_mtp_fusion="unknown"),
    dict(dfly_logit_correction_rank=0),
    dict(dfly_enable_logit_correction=1),
    dict(dfly_sample_from_anchor=1),
    dict(dfly_confidence_head_with_lc=True, dfly_enable_confidence_head=False),
    dict(dfly_logit_correction_num_slots=-2),
])
def test_draft_metadata_rejects_incompatible_correction(bad):
    text = NS(model_type="hy_v4_flash", num_hidden_layers=42, hidden_size=8,
              index_topk=2048, intermediate_size=12, vocab_size=16)
    target = NS(get_text_config=lambda: text, dfly_num_hidden_layers=5,
                dfly_enable_logit_correction=True, dfly_logit_correction_rank=3,
                dfly_mask_token_id=10, dfly_use_mtp_fuse012=True)
    valid = dfly_config._derive_dfly_config(
        target, target_config=target, target_model_type="hy_v4_flash")
    assert valid.mtp_fusion == "fuse012"
    assert valid.enable_logit_correction and not valid.enable_hidden_correction
    assert text.num_hidden_layers == 42 and valid.num_hidden_layers == 5
    vars(target).update(bad)
    with pytest.raises(ValueError):
        dfly_config._derive_dfly_config(
            target, target_config=target, target_model_type="hy_v4_flash")


@pytest.mark.parametrize("width", [1, 2, 5, 7])
@pytest.mark.parametrize("fuse012", [False, True])
def test_fuse_only_selected_positions(width, fuse012):
    layer = bare(dfly.HYV4DFlyFusion)
    layer.enorm, layer.hnorm = nn.Identity(), nn.Identity()
    layer.eh_proj = Linear(torch.tensor([[1., 0., 2., 0.], [0., 1., 0., 2.]]))
    layer.gate = torch.tensor([1., 0.5])
    layer.gate1 = torch.tensor([0., 1.]) if fuse012 else None
    layer.gate2 = torch.tensor([-1., 2.]) if fuse012 else None
    inputs = torch.arange(4 * width, dtype=torch.float32).view(2, width, 2)
    hidden = torch.tensor([[5., 6.], [7., 8.]])
    fused = inputs[:, 0] + 2 * hidden
    expected = inputs.clone()
    for pos, gate in enumerate((layer.gate, layer.gate1, layer.gate2)):
        if pos < width and gate is not None:
            expected[:, pos] += gate * fused
    torch.testing.assert_close(layer(inputs.clone(), hidden), expected)
    torch.testing.assert_close(layer(inputs[:, 0], hidden), expected[:, 0])


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("slot", [0, 4, 6])
def test_logit_correction_and_confidence_match_dense_formula(slot, inplace):
    generator = torch.Generator().manual_seed(41)

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    m = bare(dfly.HYV4DFlyLogitCorrection)
    m.hidden_norm = nn.RMSNorm(4, eps=1e-5)
    m.embed_norm = nn.RMSNorm(4, eps=1e-5)
    gate, up, down, out = rand(8, 8), rand(8, 8), rand(3, 8), rand(11, 3)
    m.gate_up_proj = Linear(torch.cat((gate, up)))
    m.act = lambda x: F.silu(x[:, :8]) * x[:, 8:]
    m.down_proj, m.out_proj = Linear(down), Linear(out)
    m.slot_scale = torch.arange(1, 8).float() / 7.
    hidden, emb, base = rand(2, 4), rand(2, 4), rand(2, 11)
    x = torch.cat((F.rms_norm(hidden, (4,), eps=1e-5),
                   F.rms_norm(emb, (4,), eps=1e-5)), -1)
    expected_low = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T * m.slot_scale[slot]
    before = base.clone()
    actual, low = m(base, hidden, emb, slot, inplace=inplace)
    torch.testing.assert_close(low, expected_low)
    torch.testing.assert_close(actual, before + expected_low @ out.T)
    assert (actual.data_ptr() == base.data_ptr()) is inplace
    if not inplace:
        torch.testing.assert_close(before, base)
    with pytest.raises(ValueError, match="slot"):
        m(base, hidden, emb)
    head = dfly.HYV4DFlyConfidenceHead(7)
    expected = F.linear(torch.cat((hidden, low), -1), head.proj.weight, head.proj.bias)
    torch.testing.assert_close(head(hidden, low), expected[:, 0])


@pytest.mark.parametrize("steps", [1, 5, 7])
@pytest.mark.parametrize("anchor", [False, True])
def test_query_propagates_previous_token_and_excludes_padding(steps, anchor):
    width = steps + int(not anchor)
    seen, projections = [], []

    def correction(base, state, prev, *, slot, inplace):
        assert slot == len(seen) and inplace
        seen.append((int(state[0, 0]), int(prev[0, 0])))
        assert base.shape == (2, 32)
        return F.one_hot(prev[:, 0].long() + 1, 32).float(), state

    class ToyDraft(nn.Module):
        model = NS(sample_from_anchor=anchor, query_width=width,
                   mtp_fusion=lambda blocks, hidden: blocks,
                   logit_correction=correction if anchor else None)

        def forward(self, *, input_ids, positions, inputs_embeds):
            return positions[:, None].float()

        def embed_input_ids(self, ids):
            return ids[:, None].float()

        def compute_logits(self, states):
            projections.append(states.shape[0])
            return torch.zeros(states.shape[0], 32)

        def apply_hidden_correction(self, state, prev):
            seen.append((int(state[0, 0]), int(prev[0])))
            return F.one_hot(prev + 1, 32).float()

    def sample(step, state, *, logits=None, low=None):
        if anchor:
            torch.testing.assert_close(low, state)
        return (logits if anchor else state).argmax(-1)

    output = torch.full((3, steps), -10, dtype=torch.long)
    query = dfly_speculator.HYV4DFlyQueryModel(ToyDraft(), output, sample)
    ids = torch.zeros((2, width), dtype=torch.long)
    ids[:, 0] = torch.tensor([3, 4])
    got = query(ids.flatten(), torch.arange(2 * width),
                torch.zeros(2, 1), torch.tensor([True, False]))
    assert got[0].tolist() == list(range(4, 4 + steps))
    assert got[1].tolist() == [-1] * steps and output[2].tolist() == [-10] * steps
    assert seen == [(i + int(not anchor), 3 + i) for i in range(steps)]
    assert projections == ([steps * 2] if anchor else [])


def test_corrected_logits_feed_greedy_confidence_and_sampling_cache(monkeypatch):
    draft = dfly_speculator.HYV4DFlySpeculator.__new__(dfly_speculator.HYV4DFlySpeculator)
    draft.enable_adaptive_verification = draft.use_confidence_head = True
    draft.draft_token_confidence_probs = torch.full((3, 5), -1.)
    draft.model = NS(model=NS(confidence_head_with_lc=True,
                             confidence_head=lambda h, low: h[:, 0] + low[:, 0]))
    draft.draft_logits = None
    h = torch.tensor([[1.], [-1.]])
    logits = torch.tensor([[0., 3.], [3., 0.]])
    got = draft._sample_step(1, h, logits=logits, low=2 * h)
    assert got.tolist() == [1, 0]
    torch.testing.assert_close(draft.draft_token_confidence_probs[:2, 1],
                               torch.sigmoid(h[:, 0] * 3))
    assert (draft.draft_token_confidence_probs[2] == -1).all()
    draft.draft_logits = torch.zeros(2, 5, 2)
    draft.idx_mapping = torch.arange(2)
    draft.anchors = torch.tensor([3, 7])
    draft.temperature = torch.ones(2)
    draft.seeds = torch.arange(2)
    draft._step_cols = list(range(5))
    draft.use_fp64_gumbel = False

    def sample(actual, idx, temp, seeds, pos, **kw):
        assert kw["is_drafting"] and kw["apply_temperature"]
        assert pos.tolist() == [5, 9] and actual is logits
        kw["logits_cache"][:, kw["logits_cache_col"]] = actual
        return actual.argmax(-1)

    monkeypatch.setattr(dfly_speculator, "gumbel_sample", sample)
    draft._sample_step(2, h, logits=logits, low=h)
    torch.testing.assert_close(draft.draft_logits[:, 2], logits)


@pytest.mark.parametrize("shards", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batch", [1, 5, 24])
def test_shard_argmax_matches_concatenated_corrected_logits(
    monkeypatch, shards, dtype, batch
):
    rng = torch.Generator().manual_seed(45)
    buf = torch.randn(batch, shards, 521, generator=rng, dtype=dtype)
    # Equal maxima both within one partition and across partitions.
    buf[0, :, 504:506] = 10
    if batch > 1:
        buf[1, -1, -1] = 12
    for rank in range(shards):
        def gather(x, dim):
            assert dim == -1
            torch.testing.assert_close(x, buf[:, rank], rtol=0, atol=0)
            return buf.flatten(1)
        monkeypatch.setattr(dfly_speculator, "tensor_model_parallel_all_gather", gather)
        ids = dfly_speculator._global_argmax(buf[:, rank], graph_query=False)
        assert ids.dtype == torch.int64
        assert torch.equal(ids, buf.flatten(1).argmax(-1))


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="device required")
@pytest.mark.parametrize("width", [4096, 5121, 60416])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_graph_argmax_matches_flat_vocabulary(monkeypatch, width, dtype):
    from hcu_vllm_das.models.hy_v4_flash.dfly_argmax import greedy_ids

    # Build each rank's candidate payload using the production reducer.
    logits = torch.randn((3, 6, width), device="cuda", dtype=dtype)
    logits[:, 0] = 0
    logits[2, 1, -1] = 100
    logits[:, 2] = -float("inf")
    logits[1:, 3, -3] = float("nan")
    logits[0, 4, 3] = float("inf")
    logits[2, 4, 1] = float("nan")
    logits[:, 5, [9, -1]] = 200
    payloads = []

    def save(x, dim):
        assert dim == 0
        payloads.append(x)
        return x

    for part in logits:
        assert torch.equal(greedy_ids(part, save), part.argmax(-1))

    def gather(x, dim):
        assert dim == 0
        torch.testing.assert_close(x, payloads[1], equal_nan=True)
        return torch.cat(payloads, dim=0)

    monkeypatch.setattr(dfly_speculator, "tensor_model_parallel_all_gather", gather)
    ids = dfly_speculator._global_argmax(logits[1], graph_query=True)
    assert torch.equal(ids, logits.transpose(0, 1).flatten(1).argmax(-1))


def _draft_shards():
    return NS(
        lm_head=NS(tp_size=3, num_embeddings_per_partition=12, num_embeddings=36,
                   org_vocab_size=36),
        model=NS(logit_correction=NS(out_proj=NS(
            tp_size=3, output_size_per_partition=12, gather_output=True,
        )), query_width=2, sample_from_anchor=True),
        logits_processor=NS(org_vocab_size=36, logits_as_input=False),
    )


def test_shard_admission_preserves_full_logits():
    for attribute, value in [
        ("num_embeddings_per_partition", 13), ("org_vocab_size", 35),
        ("num_embeddings", 35), ("tp_size", 1),
    ]:
        model = _draft_shards()
        setattr(model.lm_head, attribute, value)
        assert not dfly_speculator._can_shard_correction(model)
    model = _draft_shards()
    assert dfly_speculator._can_shard_correction(model)
    full = dfly_speculator.HYV4DFlyQueryModel(
        model, torch.empty(3, 2), lambda: None, greedy_only=False,
    )
    assert not full.sharded and model.model.logit_correction.out_proj.gather_output
    model.model.logit_correction.out_proj.tp_size = 2
    assert not dfly_speculator._can_shard_correction(model)
    model.model.logit_correction = None
    assert not dfly_speculator._can_shard_correction(model)


def test_greedy_correction_uses_previous_global_id(monkeypatch):
    draft = _draft_shards()
    history = []
    class Correction:
        out_proj = draft.model.logit_correction.out_proj

        def __call__(self, base, hidden, previous, slot, inplace):
            assert not self.out_proj.gather_output and inplace
            history.append(previous[:, 0].tolist())
            # Local winner changes after applying the correction.
            base[:, 7] += 10
            return base, hidden

    def project(head, states, *, skip_gather):
        assert head is draft.lm_head and skip_gather and len(states) == 4
        return torch.zeros(4, 12)

    # Rank 1 wins step 0, its token is the input to step 1. Rank 0 wins
    # the following tie and the inactive row must never be published.
    def gather(local, dim):
        assert dim == -1 and (local.argmax(-1) == 7).all()
        other = local.clone()
        if len(history) == 1:
            other[:, 4] = 11
        return torch.cat((local, other, local), dim=-1)

    monkeypatch.setattr(dfly_speculator, "tensor_model_parallel_all_gather", gather)
    class Draft(nn.Module):
        model = draft.model
        lm_head = draft.lm_head
        model.logit_correction = Correction()
        model.mtp_fusion = lambda x, y: x

        def embed_input_ids(self, ids):
            return ids[:, None].float()

        def forward(self, *, input_ids, positions, inputs_embeds):
            return inputs_embeds

    project.org_vocab_size = 36
    project.logits_as_input = False
    model = Draft()
    model.logits_processor = project
    out = torch.full((3, 2), -99, dtype=torch.long)
    query = dfly_speculator.HYV4DFlyQueryModel(
        model, out, lambda: None, greedy_only=True,
    )
    query(torch.tensor([5, 0, 8, 0]), torch.arange(4), torch.ones(2, 1),
          torch.tensor([True, False]))
    assert history == [[5, 8], [16, 16]]
    assert out.tolist() == [[16, 7], [-1, -1], [-99, -99]]
