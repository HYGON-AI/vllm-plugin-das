# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP arithmetic for the Flash PCP global-write path, including Graph replay.

Adapted from vLLM PR71040, commit c7525c62d62875c47b7b3262e78f54d1ec5f278e.
This checks rank-major restoration and real pool/tail kernels on one HCU;
it does not test a distributed collective, full model, PD, or performance.
"""

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("three_axis", [False, True])
@pytest.mark.parametrize("use_graph", [False, True])
def test_split_groups_and_strided_tail_replay(three_axis, use_graph):
    assert torch.version.hip is not None and torch.cuda.is_available()
    assert torch.cuda.device_count() == 1, "Assign exactly one logical HCU device"
    from hcu_vllm_das.models.hy_v4_flash.indexpool_prepare import (
        prepare_pool_groups,
        write_tails,
    )
    from hcu_vllm_das.models.hy_v4_flash.pcp_global_write import PCPTokenMapping

    torch.manual_seed(71040)
    ratio, ring, batch, capacity = 4, 4, 3, 22
    table = torch.tensor([[3], [1], [2]], dtype=torch.int32, device="cuda")
    reference_tail = torch.zeros(4, ring, 131, device="cuda")
    storage = torch.full((4, ring + 3, 131), -73.0, device="cuda")
    actual_tail = storage[:, :ring]
    actual_tail.zero_()
    mapping = PCPTokenMapping(
        torch.zeros(capacity, dtype=torch.long, device="cuda"),
        torch.zeros(capacity, dtype=torch.bool, device="cuda"),
    )
    keys_buffer = torch.zeros(capacity, 128, dtype=torch.bfloat16, device="cuda")
    positions_buffer = torch.zeros(
        (capacity, 3) if three_axis else (capacity,), dtype=torch.long, device="cuda"
    )
    starts_buffer = torch.zeros(batch + 1, dtype=torch.int32, device="cuda")
    lengths_buffer = torch.zeros(batch, dtype=torch.int32, device="cuda")

    def run():
        restored_keys = mapping.restore(keys_buffer)
        restored_positions = mapping.restore(positions_buffer).movedim(0, -1)
        result = prepare_pool_groups(
            restored_keys, restored_positions, actual_tail, table,
            starts_buffer, lengths_buffer, capacity, ratio,
        )
        write_tails(restored_keys, restored_positions, actual_tail, table,
                    starts_buffer, lengths_buffer)
        return result

    if use_graph:
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
    contexts = torch.zeros(batch, dtype=torch.int32, device="cuda")
    for query_lens in ([13, 7, 1], [5, 1, 9], [1, 1, 0], [0, 0, 1]):
        lens = torch.tensor(query_lens, dtype=torch.int32, device="cuda")
        starts = torch.cat((lens.new_zeros(1), lens.cumsum(0).int()))
        tokens = sum(query_lens)
        requests = torch.repeat_interleave(torch.arange(batch, device="cuda"), lens)
        logical = contexts[requests] + torch.arange(tokens, device="cuda") - starts[requests]
        positions = torch.stack((logical, logical * 2, logical * 3)) if three_axis else logical
        keys = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
        lengths = contexts + lens
        raw, coords, owners, groups, active = prepare_pool_groups(
            keys, positions, reference_tail, table, starts, lengths, tokens, ratio,
        )
        # Every completed group straddles the two rank buffers. Later chunks
        # retain a partial group; the final chunk leaves the second rank idle.
        order = torch.full((2, capacity // 2), -1, dtype=torch.long, device="cuda")
        for rank in range(2):
            rows = torch.arange(rank, tokens, 2, device="cuda")
            order[rank, :rows.numel()] = rows
        order = order.flatten()
        keys_buffer.copy_(keys[order.clamp(min=0)])
        keys_buffer[order < 0] = float("nan")
        positions_buffer.copy_(positions[..., order.clamp(min=0)].movedim(-1, 0))
        mapping.restore_indices.zero_()
        mapping.restore_indices[order[order >= 0]] = torch.arange(
            capacity, device="cuda"
        )[order >= 0]
        mapping.restore_mask.copy_(torch.arange(capacity, device="cuda") < tokens)
        starts_buffer.copy_(starts)
        lengths_buffer.copy_(lengths)
        if use_graph:
            graph.replay()
            result = captured
        else:
            result = run()
        actual_raw, actual_coords, actual_owners, actual_groups, actual_live = result
        torch.testing.assert_close(actual_owners[actual_live], owners[active])
        torch.testing.assert_close(actual_groups[actual_live], groups[active])
        torch.testing.assert_close(actual_raw[actual_live], raw[active], rtol=0, atol=0)
        torch.testing.assert_close(actual_coords[..., actual_live], coords[..., active],
                                   rtol=0, atol=0)
        write_tails(keys, positions, reference_tail, table, starts, lengths)
        torch.testing.assert_close(actual_tail, reference_tail, rtol=0, atol=0)
        assert (storage[:, ring:] == -73).all()
        contexts = lengths
