# SPDX-License-Identifier: Apache-2.0
"""Validate decode metadata before Core copies request IDs into its workspace."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader


@pytest.mark.parametrize("ids", [None, [0], [[0, 1]], [0, 1, 2], [0, 1]])
def test_two_request_mapping_must_cover_every_row(ids):
    view = SimpleNamespace(
        attention_cache=torch.empty(2, 64, 512, dtype=torch.uint8), block_size=64,
    )
    reader = QsaPhysicalReader(view, 2, 1, "fp8_e5m2")
    logical = torch.zeros(2, 1, dtype=torch.int32)
    handle = SimpleNamespace(
        decode_batch=True, runtime=SimpleNamespace(is_group_leader=True, hot=view),
        source_block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        swap_in=Mock(return_value=(logical,)),
    )
    metadata = SimpleNamespace(
        block_size=64, query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        req_id_per_token=None if ids is None else torch.tensor(ids, dtype=torch.int32),
    )
    reader.read = Mock()
    query = torch.empty(2, 8, 256, dtype=torch.bfloat16)
    args = (handle, query, logical, metadata, torch.empty_like(query), None, None)
    if ids == [0, 1]:
        reader.decode(*args)
        assert handle.swap_in.call_args.args[0] is metadata.req_id_per_token
        reader.read.assert_called_once()
    else:
        with pytest.raises(ValueError, match="req_id_per_token"):
            reader.decode(*args)
        handle.swap_in.assert_not_called()
        reader.read.assert_not_called()
