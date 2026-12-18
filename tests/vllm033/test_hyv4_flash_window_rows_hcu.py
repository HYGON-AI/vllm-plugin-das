# SPDX-License-Identifier: Apache-2.0
"""Verify the HY4 logical SWA index buffer on changed-input HCU graph replay."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize('spans,rows,active', [
    ([1, 0, 4, 0, 3], 16, 7),
    ([0, 2, 0, 2], 12, 12),
    ([6] * 128, 768, 768),
    ([8192], 8192, 8192),
])
def test_swa_indices_follow_offsets_and_preserve_padding(spans, rows, active):
    from hcu_vllm_das.models.hy_v4_flash import swa, window_rows

    counts = torch.tensor(spans, dtype=torch.int32, device='cuda')
    starts = torch.zeros(len(spans) + 1, dtype=torch.int32, device='cuda')
    starts[1:] = counts.cumsum(0)
    lengths = counts.clone()
    out = torch.full((rows + 1, 2048), -333, device='cuda', dtype=torch.int32)
    layer = swa.FlashWindowIndexer(512, out, 'attention')
    hidden = torch.empty((rows, 1), device='cuda')
    metadata = SimpleNamespace(num_actual_tokens=active, seq_lens=lengths, query_start_loc=starts)
    ctx = SimpleNamespace(attn_metadata={'attention': metadata})
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with patch.object(swa, 'get_forward_context', lambda: ctx), torch.cuda.stream(stream):
        if torch.cuda.get_device_properties().gcnArchName.split(':')[0] == 'gfx936':
            with patch.object(swa, 'is_hcu_platform', lambda: True), patch.object(
                window_rows, 'write_window_rows', wraps=window_rows.write_window_rows,
            ) as write:
                layer(hidden, None, None)
                write.assert_called_once()
                with torch.cuda.graph(graph, stream=stream):
                    layer(hidden, None, None)
        else:
            # Exercise the same kernel directly on the other HCU CI runners.
            window_rows.write_window_rows(out[:rows], lengths, starts, active)
            with torch.cuda.graph(graph, stream=stream):
                window_rows.write_window_rows(out[:rows], lengths, starts, active)
    torch.cuda.current_stream().wait_stream(stream)
    for offset in (0, 511, 8192):
        counts = counts.flip(0)
        spans = spans[::-1]
        lengths.copy_(counts + offset)
        starts[1:] = counts.cumsum(0)
        graph.replay()
        positions = torch.cat([torch.arange(offset, offset + size) for size in spans])
        live = min(active, positions.numel())
        logical = torch.full((rows,), -1, device='cuda', dtype=torch.int64)
        logical[:live] = positions[:live].to('cuda')
        assert torch.equal(out[:rows], swa.window_indices(logical, 512, 2048))
        assert (out[rows] == -333).all()
