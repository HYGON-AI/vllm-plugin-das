# SPDX-License-Identifier: Apache-2.0
"""PLE graphs can retain a wider request axis than the next prefill."""

import sys
from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das.qwen4_fast_metadata import install_ple_graph_boundaries


@pytest.fixture
def state(monkeypatch):
    class State:
        uses_ngram_embedding = True

        def __init__(self):
            self.ple_query_start_loc = torch.zeros(9, dtype=torch.int32)

        def prepare_inputs(self, batch, req_states):
            if not self.uses_ngram_embedding:
                return req_states
            view = self.ple_query_start_loc[: batch.num_reqs_after_padding + 1]
            view.copy_(batch.offsets)
            return {"query_start_loc": view}

    monkeypatch.setitem(
        sys.modules,
        "vllm.models.qwen4_exp.amd.model_state",
        SimpleNamespace(Qwen4ExpModelState=State),
    )
    install_ple_graph_boundaries()
    wrapped = State.prepare_inputs
    install_ple_graph_boundaries()
    assert State.prepare_inputs is wrapped
    return State()


def prepare(state, offsets):
    batch = SimpleNamespace(
        offsets=torch.tensor(offsets, dtype=torch.int32),
        num_reqs_after_padding=len(offsets) - 1,
    )
    return state.prepare_inputs(batch, None)["query_start_loc"]


@pytest.mark.parametrize("offsets", [[0, 291], [0, 32, 67, 67], [0]])
def test_captured_request_search_after_batch_shrinks(state, offsets):
    captured = prepare(state, list(range(0, 65, 8)))
    active = prepare(state, offsets)
    assert captured.data_ptr() == active.data_ptr()
    assert active.tolist() == offsets
    assert captured.tolist() == offsets + [offsets[-1]] * (9 - len(offsets))
    positions = torch.arange(offsets[-1], dtype=torch.int32)
    assert torch.equal(
        torch.searchsorted(captured, positions, right=True),
        torch.searchsorted(active, positions, right=True),
    )
    assert prepare(state, list(range(9))).tolist() == list(range(9))


def test_non_ple_state_passes_through(state):
    state.uses_ngram_embedding = False
    del state.ple_query_start_loc
    original = {}
    assert state.prepare_inputs(None, original) is original
