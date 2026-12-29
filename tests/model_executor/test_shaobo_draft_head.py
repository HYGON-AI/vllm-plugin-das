# SPDX-License-Identifier: Apache-2.0
"""The optional Q27 draft optimization needs a compatible verification cache."""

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
