# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the sparse-indexer effective logits width.

The paged-MQA decode scorer materialises fp32 ``[rows, width]`` logits, so the
width argument dominates its cost (measured rows=128: width 128 -> 0.005 ms,
width 800000 -> 0.767 ms). The scorer contract only requires
``next_n <= context_lens[b] <= min(width, T * S)``, hence the width may be the
padded maximum context of the step instead of the model max length.
"""

import pytest
import torch

from vllm_hcu.platforms import envs as henvs
from vllm_hcu.v1.attention.ops.rocm_aiter_mla_sparse import (
    _PAGED_MQA_LOGITS_WIDTH_ALIGN as ALIGN,
)
from vllm_hcu.v1.attention.ops.rocm_aiter_mla_sparse import (
    _effective_paged_mqa_logits_width as eff_width,
)

MODEL_MAX = 800000


@pytest.fixture(autouse=True)
def _eager_no_capture(monkeypatch):
    """Pretend we are outside graph capture and the optimisation is enabled."""
    monkeypatch.delenv("VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return None


def ctx(*values):
    return torch.tensor(values, dtype=torch.int32)


def test_width_is_padded_max_context():
    assert eff_width(ctx(1), MODEL_MAX) == ALIGN
    assert eff_width(ctx(128), MODEL_MAX) == 128
    assert eff_width(ctx(131072), MODEL_MAX) == 131072
    assert eff_width(ctx(131073), MODEL_MAX) == 131136


def test_width_uses_largest_context_of_the_step():
    assert eff_width(ctx(128, 1024, 32768), MODEL_MAX) == 32768
    # 2-D [B, next_n] context lens (per query token) is accepted as well.
    grid = torch.arange(1, 7, dtype=torch.int32).reshape(2, 3) * 1000
    assert eff_width(grid, MODEL_MAX) == 6016


def test_width_is_always_aligned_and_covers_every_context():
    sizes = (1, 7, 63, 64, 65, 1000, 65536, 200000, 799999)
    for size in sizes:
        width = eff_width(ctx(size), MODEL_MAX)
        assert width % ALIGN == 0
        assert size <= width <= MODEL_MAX


def test_width_never_exceeds_model_max():
    assert eff_width(ctx(MODEL_MAX), MODEL_MAX) == MODEL_MAX
    assert eff_width(ctx(MODEL_MAX + 1), MODEL_MAX) == MODEL_MAX


@pytest.mark.parametrize("bad", [None, torch.empty(0, dtype=torch.int32), ctx(0)])
def test_conservative_fallbacks_keep_model_width(bad):
    assert eff_width(bad, MODEL_MAX) == MODEL_MAX


def test_env_switch_disables_the_optimisation(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH", "0")
    assert henvs.VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH is False
    assert eff_width(ctx(128), MODEL_MAX) == MODEL_MAX
    monkeypatch.setenv("VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH", "1")
    assert henvs.VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH is True
    assert eff_width(ctx(128), MODEL_MAX) == 128


def test_graph_capture_keeps_model_width(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert eff_width(ctx(128), MODEL_MAX) == MODEL_MAX


def test_invalid_model_max_keeps_input(monkeypatch):
    assert eff_width(ctx(128), 0) == 0
    assert eff_width(ctx(128), -1) == -1
