"""PCP coordinates must follow actual segments, including cached/decode rows."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import model_state as state
from hcu_vllm_das.models.hy_v4_flash.pcp_positions import prepare_pcp_positions


@pytest.mark.parametrize("pcp,has_rope", [(None, True), (NS(), False), (NS(), True)])
def test_preserves_parent_inputs_and_only_updates_pcp_positions(monkeypatch, pcp, has_rope):
    parent_positions, corrected_positions, lookback = object(), object(), object()
    inputs = {"positions": parent_positions, "lookback_token_ids": lookback}
    calls = []
    monkeypatch.setattr(state.DeepseekV41ModelState, "prepare_inputs",
                        lambda self, batch, requests: inputs)
    monkeypatch.setattr(state, "prepare_pcp_positions",
                        lambda rope, batch, requests: calls.append((rope, batch, requests)))
    rope = NS(get_positions=lambda count: corrected_positions) if has_rope else None
    runner = object.__new__(state.HYV4FlashModelState)
    runner.rope_state = rope
    batch, requests = NS(pcp=pcp, num_tokens_after_padding=8), object()
    result = runner.prepare_inputs(batch, requests)
    assert result is inputs and result["lookback_token_ids"] is lookback
    active = pcp is not None and has_rope
    assert result["positions"] is (corrected_positions if active else parent_positions)
    assert calls == ([(rope, batch, requests)] if active else [])


def fixture(device):
    dimensions, model_length, capacity = 3, 4096, 2048
    values = torch.arange(2 * dimensions * model_length, dtype=torch.int32,
                          device=device).reshape(2 * dimensions, model_length)
    rope = NS(num_dims=dimensions, max_num_tokens=capacity,
        positions=torch.full((dimensions, capacity + 1), -999, dtype=torch.int64, device=device),
        prefill_positions=NS(gpu=values),
        prefill_delta=NS(gpu=torch.tensor([7, 19], dtype=torch.int32, device=device)))
    requests = NS(prefill_len=NS(gpu=torch.tensor([2048, 1024], dtype=torch.int32, device=device)))
    return rope, requests


def run_case(device, positions, ids, starts, padding):
    rope, requests = fixture(device)
    count = len(positions)
    batch = NS(pcp=NS(), num_reqs=len(ids), num_tokens=count,
        num_tokens_after_padding=count + padding,
        positions=torch.tensor(positions + [0] * padding, dtype=torch.int64, device=device),
        idx_mapping=torch.tensor(ids, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device))
    prepare_pcp_positions(rope, batch, requests)
    expected = torch.zeros(3, count + padding, dtype=torch.int64)
    for segment, request_id in enumerate(ids):
        for row in range(starts[segment], starts[segment + 1]):
            position = positions[row]
            if position < (2048, 1024)[request_id]:
                expected[:, row] = torch.tensor([
                    (3 * request_id + dimension) * 4096 + position for dimension in range(3)])
            else:
                expected[:, row] = position + (7, 19)[request_id]
    assert torch.equal(rope.positions[:, :count + padding].cpu(), expected)
    assert torch.all(rope.positions[:, count + padding:] == -999)
    return rope, requests, batch, expected


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HIP/CUDA")


@GPU
@pytest.mark.parametrize("tail", [256, 512, 2048])
@pytest.mark.parametrize("rank", [0, 1])
def test_cold_and_cached_dual_chunks(tail, rank):
    chunk, base = tail // 4, 2048 - tail
    positions = (list(range(base + rank * chunk, base + (rank + 1) * chunk))
                 + list(range(base + (3 - rank) * chunk, base + (4 - rank) * chunk)))
    run_case("cuda", positions, [0, 0], [0, chunk, 2 * chunk], 7)


@GPU
def test_permuted_requests_empty_segments_decode_and_padding():
    run_case("cuda", [900, 901, 2048, 2049, 1024], [1, 0, 0, 1], [0, 2, 2, 4, 5], 3)


@GPU
def test_empty_batch_clears_padding():
    run_case("cuda", [], [], [0], 4)


@GPU
def test_graph_replay_reads_changed_positions_and_keeps_output_storage():
    rope, requests, batch, _ = run_case("cuda", [1792, 1793, 1984, 1985],
                                        [0, 0], [0, 2, 4], 4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare_pcp_positions(rope, batch, requests)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    pointer = rope.positions.data_ptr()
    with torch.cuda.graph(graph):
        prepare_pcp_positions(rope, batch, requests)
    for positions in ([1536, 1537, 1920, 1921], [2048, 2049, 2050, 2051]):
        batch.positions[:4].copy_(torch.tensor(positions, device="cuda"))
        graph.replay()
        actual = rope.positions[:, :8].cpu()
        expected = torch.zeros(3, 8, dtype=torch.int64)
        for row, position in enumerate(positions):
            expected[:, row] = (torch.arange(3) * 4096 + position
                                if position < 2048 else position + 7)
        assert torch.equal(actual, expected)
        assert rope.positions.data_ptr() == pointer
