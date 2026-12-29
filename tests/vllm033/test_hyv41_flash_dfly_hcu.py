# SPDX-License-Identifier: Apache-2.0
"""Live HIP graph checks for the Flash draft query ABI, with and without an anchor."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash.dfly_inputs import (
    build_dfly_reuse_indices,
    prepare_dfly_inputs,
    write_dfly_query_slots,
)
from hcu_vllm_das.models.hy_v4_flash.dfly_speculator import HYV4DFlySpeculator


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires an HCU HIP device",
)


@pytest.mark.parametrize("width", [1, 5, 6, 7])
@pytest.mark.parametrize("with_rope", [False, True])
@torch.inference_mode()
def test_anchor_queries_fill_exact_boundary_and_replay_under_padding(width, with_rope):
    # Slots 0 and 1 start at the final valid anchor and one token too late.
    device = torch.device("cuda", 0)
    batch, live, hidden, limit, topk = 4, 3, 3072, 8192, 2048
    rows = batch * width
    cap = rows + 3

    def full(size, value=-7, dtype=torch.int32):
        return torch.full(size, value, device=device, dtype=dtype)

    def ten(values, dtype=torch.int32):
        return torch.tensor(values, device=device, dtype=dtype)

    out = dict(
        input_ids=full((cap,)), positions=full((cap,), dtype=torch.int64),
        is_padding=full((cap,), False, torch.bool), query_start_loc=full((batch + 1,)),
        seq_lens=full((batch,)), active=full((batch,), False, torch.bool),
        source_rows=full((batch,), dtype=torch.int64),
        anchors=full((batch,), dtype=torch.int64),
        target_hidden_out=full((batch, hidden), 0, torch.bfloat16),
        mrope_positions=full((3, cap), dtype=torch.int64) if with_rope else None,
        draft_idx_mapping=full((batch,), dtype=torch.int64),
        out_temperature=full((8,), 0., torch.float32),
        out_seeds=full((8,), 0, torch.int64),
    )
    anchor = limit - width
    inputs = dict(
        target_query_start_loc=ten([0, 2, 4, 6]),
        target_positions=ten([anchor-2, anchor-1, anchor-1, anchor, 18, 19], torch.int64),
        idx_mapping=ten([5, 1, 6]), num_sampled=ten([1, 1, 0]),
        num_rejected=ten([0, 0, 0]),
        last_sampled=torch.arange(16, device=device).view(8, 2) + 1000,
        target_hidden=torch.randn(6, hidden, device=device, dtype=torch.bfloat16),
        mrope_delta=torch.arange(8, device=device, dtype=torch.int32) * 7 if with_rope else None,
        temperature=torch.arange(8, device=device, dtype=torch.float32) + .5,
        seeds=torch.arange(8, device=device, dtype=torch.int64) + 17,
        max_model_len=ten(limit), mask_token_id=120009, query_width=width,
        num_reqs=live, padded_batch=batch,
    )
    slots = full((cap,), dtype=torch.int64)
    table = full((batch, limit // 64), 19)
    snapshots = full((5, 6, topk), 1)
    layer_slots = ten([0, 2, 4, 1, 3])
    indices = full((5, cap, 2176))

    def run():
        prepare_dfly_inputs(**out, **inputs)
        write_dfly_query_slots(slots, out["positions"], out["active"], table, 64,
                               inputs["max_model_len"], width, batch)
        build_dfly_reuse_indices(indices, snapshots, layer_slots, out["active"],
                                 out["source_rows"], out["anchors"], topk, 0, width, batch)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for offset in (0, 2):
        inputs["target_positions"].sub_(offset)
        inputs["last_sampled"].add_(offset)
        graph.replay()
        live_mask = [True, bool(offset), False, False]
        assert out["active"].tolist() == live_mask
        assert out["draft_idx_mapping"].tolist() == [5, 1 if offset else -1, -1, -1]
        assert out["query_start_loc"].tolist() == [i * width for i in range(batch + 1)]
        for i, enabled in enumerate(live_mask):
            start = anchor + i - offset
            ids = out["input_ids"][i * width:(i + 1) * width]
            positions = out["positions"][i * width:(i + 1) * width]
            expected = list(range(start, start + width)) if enabled else list(range(width))
            assert positions.tolist() == expected
            assert ids[0].item() == ([1010, 1002][i] + offset if enabled else 0)
            assert (ids[1:] == 120009).all()
            expected_slots = [19 * 64 + p % 64 if enabled else -1 for p in expected]
            assert slots[i * width:(i + 1) * width].tolist() == expected_slots
            if with_rope:
                delta = (5 if i == 0 else 1) * 7
                rope = [p + delta if enabled else 0 for p in expected]
                assert out["mrope_positions"][:, i * width:(i + 1) * width].tolist() == [rope] * 3
            for q in range(width):
                block = indices[:, i * width + q]
                assert (block[:, :topk] == (1 if enabled else -1)).all()
                tail = expected[:q + 1] if enabled else []
                assert block[:, topk:topk + len(tail)].tolist() == [tail] * 5
                assert (block[:, topk + len(tail):] == -1).all()
        assert (out["positions"][rows:] == -7).all()
        assert (slots[rows:] == -7).all() and (indices[:, rows:] == -7).all()
        torch.testing.assert_close(out["target_hidden_out"][:live], inputs["target_hidden"][1::2])


@pytest.mark.parametrize("probabilistic", [False, True])
@torch.inference_mode()
def test_corrected_logits_and_native_confidence_replay(probabilistic):
    device = torch.device("cuda", 0)
    draft = HYV4DFlySpeculator.__new__(HYV4DFlySpeculator)
    draft.enable_adaptive_verification = draft.use_confidence_head = True
    draft.use_fp64_gumbel = False
    draft.anchors = torch.arange(4, device=device) + 17
    draft.idx_mapping = torch.tensor([3, 1, 2, -1], device=device)
    draft.temperature = torch.zeros(8, device=device)
    draft.seeds = torch.arange(8, device=device) + 7
    draft._step_cols = torch.arange(7, dtype=torch.int32, device=device)
    draft.draft_logits = torch.zeros(8, 7, 64, device=device) if probabilistic else None
    draft.draft_token_confidence_probs = torch.zeros(4, 7, device=device)
    draft.model = NS(model=NS(confidence_head_with_lc=True,
                             confidence_head=lambda h, lc: h[:, 0] + lc[:, 0]))
    hidden = torch.zeros(4, 3072, device=device)
    low = torch.zeros(4, 128, device=device)
    logits = torch.randn(4, 64, device=device)

    def run():
        return draft._sample_step(6, hidden, logits=logits, low=low)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = run()
    for value in (0., 1., -2.):
        logits.normal_()
        low.fill_(value)
        hidden.fill_(2. * value)
        graph.replay()
        torch.testing.assert_close(output[:3].long(), logits[:3].argmax(-1))
        torch.testing.assert_close(draft.draft_token_confidence_probs[:3, 6],
                                   torch.sigmoid(hidden[:3, 0] + low[:3, 0]))
