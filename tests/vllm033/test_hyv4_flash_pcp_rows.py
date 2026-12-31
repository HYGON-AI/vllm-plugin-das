# SPDX-License-Identifier: Apache-2.0
"""PCP gathers use rank-major rows with the group's existing transport."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash.pcp_rows import gather_rows


@pytest.mark.parametrize("peers", [2, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8, torch.int64])
def test_uniform_rows(peers, dtype):
    source = torch.arange(60).reshape(5, 1, 12).to(dtype)[..., ::2]
    expected = torch.cat([source + i for i in range(peers)])

    def transfer(out, rows):
        assert rows.is_contiguous()
        assert out.is_contiguous() and out.device == rows.device
        assert out.dtype == rows.dtype and out.shape == expected.shape
        torch.testing.assert_close(rows, source)
        out.copy_(expected)

    comm = NS(disabled=False, all_gather=Mock(side_effect=transfer))
    group = NS(world_size=peers, device_communicator=NS(pynccl_comm=comm),
               all_gather=Mock())
    torch.testing.assert_close(gather_rows(group, source), expected)
    comm.all_gather.assert_called_once()
    group.all_gather.assert_not_called()


@pytest.mark.parametrize("transport", [None, NS(disabled=True)])
def test_coordinator_fallback(transport):
    source = torch.arange(64).reshape(8, 8)[:, ::2]
    group = NS(world_size=2, device_communicator=NS(pynccl_comm=transport),
               all_gather=Mock(return_value=torch.cat([source, source])))
    result = gather_rows(group, source)
    torch.testing.assert_close(result, torch.cat([source, source]))
    args = group.all_gather.call_args
    assert args.args[0].is_contiguous() and args.kwargs == {"dim": 0}


def test_failure_is_not_retried_on_another_collective():
    comm = NS(disabled=False, all_gather=Mock(side_effect=RuntimeError("launch")))
    group = NS(world_size=2, device_communicator=NS(pynccl_comm=comm),
               all_gather=Mock())
    with pytest.raises(RuntimeError, match="launch"):
        gather_rows(group, torch.ones(3, 5))
    group.all_gather.assert_not_called()
