# SPDX-License-Identifier: Apache-2.0
"""Check the selected logical groups, including padded requests, on HCU."""

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("rows,width,mode", [
    (12, 16896, "NONE"),  # V2 FULL capture
    (18, 2112, "PIECEWISE"),
])
@torch.inference_mode()
def test_group_selection_tracks_graph_inputs(rows, width, mode):
    from hcu_vllm_das.models.hy_v4_flash import paged_mqa_deepgemm as mqa

    cfg = NS(cache_config=NS(cache_dtype="fp8_ds_mla"),
             parallel_config=NS(tensor_parallel_size=4),
             attention_config=NS(hisparse_config={}))
    scorer = mqa.resolve_deepgemm_scorer(cfg, 16, 4, 511)
    if scorer is None:
        pytest.skip("requires the gfx936 DeepGEMM H16 paged scorer")

    # Identical Q/K and positive weights make rank depend only on the scale
    # stored in the page tail. Every valid key has a distinct scale.
    pages = width // 64
    cache = torch.empty_strided((pages, 64, 132), (1385472, 132, 1),
                                device="cuda", dtype=torch.uint8)
    raw = cache.view(pages, -1)
    ones = torch.ones((pages, 8192), device="cuda").to(torch.float8_e4m3fn)
    raw[:, :8192].copy_(ones.view(torch.uint8))
    scales = torch.arange(1, width + 1, device="cuda", dtype=torch.float32)
    raw[:, 8192:].view(torch.float32).copy_(scales.view(pages, 64))
    query = ones[:rows, :2048].contiguous().view(torch.float8_e4m3fn)
    query = query.view(rows, 1, 16, 128)
    weights = torch.ones(rows, 16, device="cuda")
    ids = torch.arange(pages, device="cuda", dtype=torch.int32)
    table = ids.expand(rows, -1).clone()
    upper = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    assert mqa.use_deepgemm_scorer(scorer, getattr(mqa.CUDAGraphMode, mode),
                                   cache, table, rows, width, rows)

    def run():
        return mqa.select_deepgemm_groups(
            scorer, query, cache, weights, upper.clamp_min(1)[:, None],
            table, width, upper,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=stream):
            output = run()
    torch.cuda.current_stream().wait_stream(stream)
    for shift in (0, 7, 13):
        table.copy_(ids.roll(shift)[None, :].expand(rows, -1))
        limits = [0, 1, 63, 64, 510, 511, 512, width - shift] + [width] * (rows - 8)
        upper.copy_(torch.tensor(limits, dtype=torch.int32, device="cuda"))
        table[0].fill_(-1)
        graph.replay()
        ordered = [page * 64 + off for page in ids.roll(shift).tolist()
                   for off in range(64)]
        expected = []
        for length in limits:
            best = sorted(range(length), key=ordered.__getitem__, reverse=True)[:511]
            expected.append(sorted(best) + [-1] * (511 - len(best)))
        assert output.tolist() == expected
