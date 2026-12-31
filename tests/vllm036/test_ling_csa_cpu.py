# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from hcu_vllm_das.models.ling_csa.csa import (
    LingCSAIndexerMetadata,
    LingCSARotary,
    csa_chunk_positions,
    csa_dense_indices,
    csa_pool_chunk,
    csa_ring_tail,
    csa_select_tokens,
    gather_verify_groups,
)
from hcu_vllm_das.models.ling_csa.registration import layer_types
from hcu_vllm_das.models.ling_csa.weights import merge_ling_mla_weights
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3TextConfig


def test_csa_text_rope_strided_decode_positions():
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    config = BailingMoeV3TextConfig(max_position_embeddings=32)
    device = "cuda" if current_platform.is_cuda_alike() and torch.cuda.is_available() else "cpu"
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device))):
        rotary = LingCSARotary(config).to(device)
        anchors = torch.tensor([[4, 4, 4], [12, 12, 12]], device=device)
        keys = torch.ones(2, 128, device=device)
        expected = rotary(keys, torch.tensor([4, 12], device=device))

        # The RoPE kernel reads positions with unit stride.
        def check_positions(module, args):
            assert args[0].is_contiguous()

        with rotary.embedding.register_forward_pre_hook(check_positions):
            actual = rotary(keys, anchors[:, 0])
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("ratio", "capacity", "prefix"),
    [(4, 4, 7), (4, 16, 11), (3, 4, 5), (5, 8, 9), (4, 16, 12)],
)
def test_csa_chunk_matches_one_shot_across_ring_wrap(ratio, capacity, prefix):
    # A speculative ring can hold multiple groups. Completed groups may be stale.
    n = prefix + 2 * ratio
    positions = torch.arange(n * 3).view(n, 3)
    rows = torch.arange(n * 8, dtype=torch.float32).view(n, 8) / 8
    bias = torch.arange(ratio, dtype=torch.float32)[:, None]

    def read_tail(data):
        ring = data.new_full((capacity, data.shape[-1]), -1)
        pending = torch.arange(prefix - prefix % ratio, prefix)
        ring[pending % capacity] = data[pending]
        return csa_ring_tail(ring, prefix, ratio)

    pooled, suffix = csa_pool_chunk(read_tail(rows), rows[prefix:], ratio, True, bias)
    anchors, tail = csa_chunk_positions(read_tail(positions), positions[prefix:], ratio)
    expected, expected_suffix = csa_pool_chunk(rows[:0], rows, ratio, True, bias)
    assert torch.equal(pooled, expected[prefix // ratio :])
    assert torch.equal(suffix, expected_suffix)
    assert torch.equal(
        anchors, positions[prefix // ratio * ratio : n // ratio * ratio : ratio]
    )
    assert torch.equal(tail, positions[n // ratio * ratio :])


def test_csa_select_tokens_dense_sparse_and_padding():
    # +0 beats -0 and earlier blocks win threshold ties. Tail tokens come last.
    scores = torch.tensor([[-0.0, 0.0, 2.0, 0.0, 100.0]]).expand(5, -1)
    lengths = torch.tensor([0, 1, 5, 6, 9])
    actual = csa_select_tokens(scores, lengths, ratio=2, budget=4)
    expected = torch.tensor(
        [
            [-1, -1, -1, -1, -1],
            [0, -1, -1, -1, -1],
            [0, 1, 2, 3, 4],
            [2, 3, 4, 5, -1],
            [2, 3, 4, 5, 8],
        ],
        dtype=torch.int32,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(csa_dense_indices(lengths[:3], 5), expected[:3])


def test_csa_verify_ignores_rejected_rows_after_chunked_prefill():
    # Only position 8 was accepted. Positions 9..11 in the ring are stale.
    logical = torch.arange(9, 12)
    starts = torch.tensor([0, 3], dtype=torch.int32)
    lengths = torch.tensor([12], dtype=torch.int32)
    slots = logical % 8 + 8
    metadata = LingCSAIndexerMetadata(
        block_table=torch.tensor([[1]], dtype=torch.int32),
        slot_mapping=slots,
        seq_lens=lengths,
        query_start_loc=starts,
        token_to_req=torch.zeros(3, dtype=torch.int32),
        logical_positions=logical,
        visible_blocks=(logical + 1) // 4,
        k_work_metadata=torch.empty((0, 2), dtype=torch.int32),
        common_slot_mapping=slots,
        num_actual_tokens=3,
        num_decodes=1,
        num_decode_tokens=3,
        num_prefills=0,
        num_prefill_tokens=0,
        max_query_len=3,
        decode_query_len=3,
        max_seq_len=12,
        storage_block_size=8,
        compress_ratio=1,
        query_start_loc_cpu=starts,
        seq_lens_cpu_upper_bound=torch.tensor([15]),
    )
    ring = torch.full((2, 8, 1), -1)
    ring[1, 0] = 8
    positions = torch.full((2, 8, 3), -1)
    positions[1, 0] = torch.tensor([8, -2, 1])
    groups, anchors, valid = gather_verify_groups(
        logical[:, None], logical[:, None].expand(-1, 3), metadata, ring, positions, 4
    )
    assert valid.all()
    assert torch.equal(groups[-1, :, 0], torch.arange(8, 12))
    assert torch.equal(anchors[-1], positions[1, 0])

    # The CPU bound would give prefix 12, dropping the accepted ring row.
    ((req, start, end, length),) = metadata.reference_chunks
    ring_id = metadata.block_table[req, 0]
    previous = csa_ring_tail(ring[ring_id], length - (end - start), 4)
    assert torch.equal(torch.cat((previous, logical[start:end, None])), groups[-1])

@pytest.mark.parametrize("bad", [[0], [0, 2], [0, False], [1, "1"]])
def test_invalid_layer_schedule(bad):
    with pytest.raises(ValueError):
        layer_types(2, bad)


def test_schedule_is_per_layer():
    assert layer_types(4, [1, 0, 0, 1]) == [
        "linear_attention", "full_attention", "full_attention", "linear_attention"
    ]


def test_split_mla_interleaved_and_missing():
    a = "model.layers.7.attention."
    b = "model.layers.15.self_attn."
    k = torch.arange(24).view(2, 3, 4)
    v = torch.arange(16).view(2, 4, 2)
    other = "model.layers.4.mlp.experts.0.gate_proj.weight_packed"
    stream = [(a+"w_vc", v), (b+"w_kc", k), (other, k), (b+"w_vc", v), (a+"w_kc", k)]
    result = dict(merge_ling_mla_weights(stream))
    assert result[other] is k
    for name in (a.replace(".attention.", ".self_attn."), b):
        merged = result[name+"kv_b_proj.weight"].view(2, 5, 4)
        torch.testing.assert_close(merged[:, :3], k)
        torch.testing.assert_close(merged[:, 3:], v.transpose(1, 2))
    with pytest.raises(ValueError, match="Incomplete"):
        list(merge_ling_mla_weights(stream[:-1]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(merge_ling_mla_weights(stream+[(a+"kv_b_proj.weight", k)]))

def test_ling_config_through_core(monkeypatch):
    from hcu_adapter.infra import hcu_env
    from vllm.plugins import load_general_plugins
    from vllm.transformers_utils.configs import bailing_moe_v3_vl

    from tests.vllm036.ling_csa_utils import bind_ling

    load_general_plugins()
    if not hcu_env.vllm_custom_ops_allowed():
        pytest.skip("HCU model backports disabled")
    bound = bind_ling(monkeypatch, bailing_moe_v3_vl)
    text = bound.BailingMoeV3TextConfig(
        num_hidden_layers=4, layer_group_size=[1, 0, 0, 1],
        index_topk=2048, index_compress_ratio=4,
    )
    assert text.index_kpool == 4
    assert text.layer_types == layer_types(4, [1, 0, 0, 1])
    assert bound.BailingMoeV3TextConfig(num_hidden_layers=4, layer_group_size=2).layer_types == [
        "linear_attention", "full_attention", "linear_attention", "full_attention"
    ]
