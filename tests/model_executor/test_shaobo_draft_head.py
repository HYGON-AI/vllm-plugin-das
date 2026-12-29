# SPDX-License-Identifier: Apache-2.0
"""The optional Q27 draft optimization needs a compatible verification cache."""

import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.model_executor.layers.shaobo_qwen35 import draft_head


@pytest.mark.parametrize(
    "case",
    [
        "local_argmax",
        "other_draft",
        "greedy",
        "synthetic",
        "steps",
        "missing",
        "short_cache",
        "dtype",
        "cpu",
    ],
)
def test_incompatible_proposal_keeps_stock_path(case, monkeypatch):
    draft = type("MTPSpeculator" if case != "other_draft" else "Custom", (), {})()
    draft.use_local_argmax_reduction = case == "local_argmax"
    draft.speculative_config = NS(
        draft_sample_method="greedy" if case == "greedy" else "probabilistic",
        rejection_sample_method="synthetic" if case == "synthetic" else "block",
    )
    draft.num_speculative_steps = 4 if case == "steps" else 3
    draft.draft_logits = torch.empty(
        (1, 3, 32 if case == "short_cache" else 248320),
        dtype=torch.int32 if case == "dtype" else torch.bfloat16,
        device="meta",
    )
    if case == "missing":
        draft.draft_logits = None
    if case == "cpu":
        draft.model = NS(lm_head=NS(weight=torch.empty(1)))
    pack = Mock(side_effect=AssertionError)
    monkeypatch.setattr(draft_head, "pack", pack)
    assert draft_head.make_sampler(draft, Mock()) is None
    pack.assert_not_called()


def _proposal(cache):
    draft = type("MTPSpeculator", (), {})()
    draft.speculative_config = NS(
        draft_sample_method="probabilistic", rejection_sample_method="block"
    )
    draft.num_speculative_steps = 3
    draft.draft_logits = cache
    draft.max_num_reqs = cache.size(0)
    draft.use_local_argmax_reduction = False
    draft.use_fp64_gumbel = False
    draft.sample_draft = Mock(side_effect=AssertionError("unexpected stock sampler"))
    draft.model = NS(
        lm_head=NS(
            weight=torch.empty(
                (248320, 5120), device=cache.device, dtype=torch.bfloat16
            ),
            tp_size=1,
            quant_method=type("UnquantizedEmbeddingMethod", (), {})(),
        )
    )
    return draft


@pytest.mark.parametrize(
    "strides",
    [
        (6 * 248320, 2 * 248320, 2),  # strided vocabulary
        (3 * 248320, 248319, 1),  # adjacent steps overlap
        (3 * 248320 - 1, 248320, 1),  # adjacent requests overlap
        (0, 248320, 1),  # expanded request axis
        (248320, 0, 1),  # expanded step axis
    ],
)
def test_invalid_cache_fails_before_packing(monkeypatch, strides):
    cache = torch.empty_strided(
        (2, 3, 248320), strides, dtype=torch.bfloat16, device="meta"
    )
    draft = _proposal(cache)
    pack = Mock(side_effect=AssertionError)
    monkeypatch.setattr(draft_head, "pack", pack)
    with pytest.raises(ValueError, match="draft logits"):
        draft_head.make_sampler(draft, Mock())
    pack.assert_not_called()
    draft.sample_draft.assert_not_called()


def test_undersized_request_axis_fails_before_packing(monkeypatch):
    cache = torch.empty((1, 3, 248320), dtype=torch.bfloat16, device="meta")
    draft = _proposal(cache)
    draft.max_num_reqs = 64
    pack = Mock(side_effect=AssertionError)
    monkeypatch.setattr(draft_head, "pack", pack)
    with pytest.raises(ValueError, match="draft logits"):
        draft_head.make_sampler(draft, Mock())
    pack.assert_not_called()


@pytest.mark.parametrize(
    "change",
    ["requests", "steps", "vocab", "same_shape", "resize", "argument", "attribute"],
)
def test_bound_cache_cannot_change(monkeypatch, change):
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import fusions

    cache = torch.empty((64, 3, 248320), dtype=torch.bfloat16, device="meta")
    draft = _proposal(cache)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    pack = Mock(side_effect=lambda x: (x, torch.ones(1)))
    monkeypatch.setattr(draft_head, "pack", pack)
    monkeypatch.setattr(fusions, "gemv", Mock(return_value=cache[:1, 0]))
    gumbel = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.sample.gumbel", NS(gumbel_sample=gumbel)
    )
    sample = draft_head.make_sampler(draft, Mock())
    x = draft.model.lm_head.weight[:1]
    shapes = {
        "requests": (1, 3, 248320),
        "steps": (64, 2, 248320),
        "vocab": (64, 3, 32),
    }
    replacement = cache.new_empty(shapes.get(change, cache.shape))
    if change == "resize":
        replacement = cache.resize_(64, 2, 248320)
    if change != "argument":
        draft.draft_logits = replacement
    with pytest.raises(ValueError, match="draft logits"):
        sample(
            x,
            None,
            None,
            None,
            None,
            None,
            cache if change == "attribute" else replacement,
        )
    pack.assert_called_once()
    gumbel.assert_not_called()
    draft.sample_draft.assert_not_called()


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64])
def test_proposal_dispatch_and_cache(monkeypatch, m):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import gemm
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import fusions

    # Exercise both projection branches with a padded but disjoint cache.
    cache = torch.empty((64, 3, 248336), dtype=torch.bfloat16, device="meta")[
        ..., :248320
    ]
    draft = _proposal(cache)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    scales = torch.ones(1)
    x = draft.model.lm_head.weight[:m]
    pack = Mock(side_effect=[(draft.model.lm_head.weight, scales), (x, torch.ones(m))])
    monkeypatch.setattr(draft_head, "pack", pack)
    logits = cache[:m, 0]
    mv, mm = Mock(return_value=logits), Mock(return_value=logits)
    monkeypatch.setattr(fusions, "gemv", mv)
    monkeypatch.setattr(gemm, "triton_call", mm)
    gumbel = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.sample.gumbel", NS(gumbel_sample=gumbel)
    )
    sampler = draft_head.make_sampler(draft, Mock())
    assert sampler is not None
    pos, ids, temp, seeds, step = (object() for _ in range(5))
    assert sampler(x, pos, ids, temp, seeds, step, cache) is gumbel.return_value
    assert (mv.call_count, mm.call_count) == ((1, 0) if m == 1 else (0, 1))
    assert (mv.call_args.args if m == 1 else mm.call_args.args[0])[3] is scales
    assert scales.item() == 1.125
    gumbel.assert_called_once_with(
        logits,
        ids,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=step,
        use_fp64=False,
    )
    # The stock sampler uses the same unit-stride store on cache replacement.
    with pytest.raises(ValueError, match="draft logits"):
        sampler(x, pos, ids, temp, seeds, step, cache[:1].expand_as(cache))
    draft.sample_draft.assert_not_called()


@pytest.mark.skipif(
    os.getenv("VLLM_HCU_TEST_SHAOBO_QWEN35_NATIVE") != "1",
    reason="requires the pinned gfx946 worker environment",
)
def test_full_vocabulary_draft_graph_replay():
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    device = torch.cuda.current_device()
    assert (
        torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx946"
    )
    rng = torch.Generator(device="cuda").manual_seed(426)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        cache = torch.empty((64, 3, 248320), dtype=torch.bfloat16, device="cuda")
        draft = _proposal(cache)
        weight = draft.model.lm_head.weight.normal_(std=0.02, generator=rng)
        sample = draft_head.make_sampler(draft, lambda _: None)
        assert sample is not None
        seeds = torch.arange(64, device="cuda", dtype=torch.int64) + 47
        for m in (1, 2, 4, 8, 16, 32, 64):
            x = weight.new_empty((m, 5120)).normal_(generator=rng)
            ids = torch.arange(m, device="cuda", dtype=torch.int32).flip(0)
            pos = torch.arange(m, device="cuda", dtype=torch.int64) + 82
            step = torch.zeros((), dtype=torch.int32, device="cuda")
            temp = torch.ones(64, device="cuda", dtype=torch.float32)
            sample(x, pos, ids, temp, seeds, step, cache)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                tokens = sample(x, pos, ids, temp, seeds, step, cache)
            for col, temperature in enumerate((0.0, 0.75, 1.25)):
                step.fill_(col)
                temp.fill_(temperature)
                cache.fill_(float("nan"))
                x.normal_(generator=rng)
                graph.replay()
                cached = cache[ids.long(), col]
                assert torch.isfinite(cached).all()
                for other in range(3):
                    if other != col:
                        assert torch.isnan(cache[:, other]).all()
                assert torch.isnan(cache[m:, col]).all()
                reference = gumbel_sample(
                    cached,
                    ids,
                    temp,
                    seeds,
                    pos,
                    apply_temperature=True,
                    is_drafting=True,
                )
                assert torch.equal(tokens, reference)
                target = (x @ weight.T).float() * 1.125
                relative_l2 = (cached.float() - target).norm() / target.norm()
                assert relative_l2.item() < 0.06, (m, col, relative_l2.item())
            del graph, tokens
