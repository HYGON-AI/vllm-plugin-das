"""Exercise installed Core's heterogeneous-TP transfer plans on CPU bytes."""

from types import SimpleNamespace as NS

import pytest

from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    _compute_sender_transfer_plan, _validate_asymmetric_region_lengths,
)


@pytest.mark.parametrize("producer_tp,consumer_tp", [
    (1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (4, 4),
])
@pytest.mark.parametrize("width", [8448, 2096, 167936])
def test_single_copy_of_replicated_latent_pages(producer_tp, consumer_tp, width):
    # Actual Flash pool, FP32 tail and attention page byte widths. Every TP
    # producer contains the entire latent page; query heads may still differ.
    regions = [NS(kv_block_len=width)]
    assert _validate_asymmetric_region_lengths(
        regions, regions, producer_tp, consumer_tp, True, None) is None
    source = bytes(index % 251 for index in range(width))
    for consumer_rank in range(consumer_tp):
        topology = TransferTopology(tp_rank=consumer_rank, tp_size=consumer_tp,
            block_size=64, engine_id="consumer", is_mla=True, is_mamba=False,
            total_num_kv_heads=32, attn_backends=[])
        destination, copies = bytearray(width), 0
        for producer_rank in topology.handshake_target_ranks(producer_tp):
            send, src_offset, dst_offset, length = _compute_sender_transfer_plan(
                producer_rank, producer_tp, consumer_rank, consumer_tp,
                width, width, True, None)
            if send:
                assert (src_offset, dst_offset, length) == (0, 0, width)
                destination[dst_offset:dst_offset + length] = source[src_offset:src_offset + length]
                copies += 1
        assert copies == 1 and bytes(destination) == source


def test_equal_width_head_sharded_metadata_still_fails():
    regions = [NS(kv_block_len=8448)]
    error = _validate_asymmetric_region_lengths(regions, regions, 2, 1, False, 32)
    assert "producer TP ratio" in error
