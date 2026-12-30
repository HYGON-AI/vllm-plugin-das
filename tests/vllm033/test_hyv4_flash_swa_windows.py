# SPDX-License-Identifier: Apache-2.0
"""Causal SWA windows across layers sharing a writable IndexPool buffer."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import swa


def reference(positions, window, width):
    out = torch.full((len(positions), width), -1, dtype=torch.int32)
    for row, end in enumerate(positions):
        if end >= 0:
            first = max(0, end + 1 - window)
            out[row, window - (end + 1 - first):window] = torch.arange(first, end + 1)
    return out


@pytest.mark.parametrize("window,width", [(1, 1), (5, 8), (512, 2048)])
def test_logical_prefix_and_padding(window, width):
    positions = [-1, 0, 1, 510, 511, 512, 1_000_123]
    actual = swa.window_indices(torch.tensor(positions), window, width)
    assert actual.dtype == torch.int32
    assert torch.equal(actual, reference(positions, window, width))


def test_reuse_across_layers_restores_shared_buffer(monkeypatch):
    meta = NS(query_start_loc=torch.tensor([0, 2, 2, 5, 6, 6], dtype=torch.int32),
              seq_lens=torch.tensor([2, 0, 1026, 180000, 0], dtype=torch.int32),
              num_actual_tokens=6)
    # Separate cache groups can share logical positions but never remapped pages.
    context = NS(attn_metadata={"a": meta, "b": NS(**vars(meta))}, additional_kwargs={})
    monkeypatch.setattr(swa, "get_forward_context", lambda: context)
    shared = torch.full((9, 2048), 1234, dtype=torch.int32)
    hidden = torch.empty(8, 1)
    a, b = (swa.FlashWindowIndexer(512, shared, name) for name in ("a", "b"))
    expected = reference([0, 1, 1023, 1024, 1025, 179999, -1, -1], 512, 2048)
    with patch.object(swa, "window_indices", wraps=swa.window_indices) as build:
        for layer in (a, b) * 15:
            shared[:8].fill_(999)  # Intervening IndexPool or in-place remap.
            out = layer(hidden, None, None)
            assert out.data_ptr() == shared.data_ptr()
            assert torch.equal(out, expected)
            assert (shared[8] == 1234).all()
        assert build.call_count == 1
        assert build.call_args.args[1:] == (512, 512)

        # Padding and another request layout require a new plan.
        meta.num_actual_tokens = 4
        expected[4:] = -1
        assert torch.equal(a(hidden, None, None), expected)
        meta.seq_lens = torch.tensor([4, 0, 8, 1, 0], dtype=torch.int32)
        assert torch.equal(a(hidden, None, None), reference([2, 3, 5, 6] + [-1] * 4, 512, 2048))

        # The next forward can reuse and mutate the same input storage.
        context = NS(attn_metadata={"a": meta}, additional_kwargs={})
        meta.seq_lens[0] = 7
        assert torch.equal(a(hidden, None, None), reference([5, 6, 5, 6] + [-1] * 4, 512, 2048))
        assert build.call_count == 4


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires graph replay")
def test_graph_replay_refreshes_positions_after_warmup(monkeypatch):
    meta = NS(query_start_loc=torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
              seq_lens=torch.tensor([8, 16], device="cuda", dtype=torch.int32),
              num_actual_tokens=4)
    context = NS(attn_metadata={"a": meta}, additional_kwargs={})
    monkeypatch.setattr(swa, "get_forward_context", lambda: context)
    out = torch.empty((4, 2048), device="cuda", dtype=torch.int32)
    layer = swa.FlashWindowIndexer(512, out, "a")
    hidden = torch.empty(4, 1, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(hidden, None, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            layer(hidden, None, None)
        for shift in (3, 9):
            out.fill_(123)
            meta.seq_lens.add_(shift)
            graph.replay()
            x, y = meta.seq_lens.tolist()
            assert torch.equal(out.cpu(), reference([x - 2, x - 1, y - 2, y - 1], 512, 2048))
