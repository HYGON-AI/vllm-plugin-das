# SPDX-License-Identifier: Apache-2.0
"""SWA row construction and padding in graph-owned index buffers."""
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires device")
@pytest.mark.parametrize("window,width", [(1, 1), (5, 9), (511, 512), (512, 2048), (599, 2176)])
@pytest.mark.parametrize("rows,actual", [(1, 1), (7, 5), (8, 8), (41, 7), (1024, 6)])
def test_write_window(window, width, rows, actual):
    from hcu_vllm_das.models.hy_v4_flash.swa_graph import write_window

    table = torch.tensor([0, 0, 2, 2, 5, 7, 7], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([0, 2, 0, 180000, 600, 0], dtype=torch.int32, device="cuda")
    meta = NS(query_start_loc=table, seq_lens=lengths, num_actual_tokens=actual)
    buf = torch.full((rows + 1, width + 3), 937, dtype=torch.int32, device="cuda")
    assert write_window(buf[:rows, :width], meta, window)
    ref = torch.full(buf.shape, 937, dtype=torch.int32)
    ref[:rows, :width] = -1
    for i, end in enumerate([0, 1, 179997, 179998, 179999, 598, 599][:actual]):
        ref[i, :window] = torch.arange(end + 1 - window, end + 1).clamp_min(-1)
    assert torch.equal(buf.cpu(), ref)


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires device")
def test_fallback_does_not_write():
    from hcu_vllm_das.models.hy_v4_flash.swa_graph import write_window

    out = torch.full((8, 16), 42, dtype=torch.int32, device="cuda")
    meta = NS(query_start_loc=torch.tensor([0, 2], device="cuda"),
              seq_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
              num_actual_tokens=2)
    assert not write_window(out, meta, 4)
    assert (out == 42).all()
