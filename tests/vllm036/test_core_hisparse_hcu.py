# SPDX-License-Identifier: Apache-2.0
"""Core HiSparse residency and graph replay with dtype-independent byte rows."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.hcu


@torch.inference_mode()
def test_core_hisparse_mtp3_full_union_changes_padding_on_replay():
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.hisparse import runtime as core

    from hcu_vllm_das.attention.hisparse_group import build_index_group

    device = torch.device("cuda", torch.cuda.current_device())
    topk, rows, page, width = 2051, 4, 64, 512
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=rows - 1, max_num_new_slots_for_drafting=0,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=rows),
    )

    def build(config, device):
        handle = core.create_hisparse_cache_handle(
            config, topk, is_index_group_leader=True, row_width=width,
            kv_dtype=torch.uint8, device=device,
        )
        return SimpleNamespace(cache=lambda _: handle)

    group = build_index_group(build, cfg, topk, device=device)
    handle = group.cache(0)
    runtime = handle.runtime
    assert runtime.max_union_rows == rows * topk
    pages = (runtime.hot_buffer_stride + page - 1) // page
    host = torch.empty((pages + 1) * page, width, dtype=torch.uint8, pin_memory=True)
    host.random_()
    hot = torch.zeros_like(host, device=device)
    mapping = torch.arange(1, pages + 1, dtype=torch.int32, device=device).view(1, -1)
    runtime.bind_host_cache(host)
    binding = dict(byte_offset=0, block_stride=width * page, num_blocks=pages + 1,
                   block_size=page)
    runtime.bind_hot_cache(hot.flatten(), block_table=mapping, **binding)
    runtime.request_state_indices = torch.zeros(1, dtype=torch.int32, device=device)
    reqs = torch.zeros(rows, dtype=torch.int32, device=device)
    handle.bind_cache(hot.flatten(), block_table=torch.zeros_like(mapping),
                      slot_mapping=reqs, **binding)
    logical = torch.arange(rows * topk, dtype=torch.int32, device=device).view(rows, topk)
    valid = torch.tensor([rows], dtype=torch.int32, device=device)

    def step():
        runtime.begin_forward()
        return handle.resolve_residency(
            reqs, mapping, logical, block_size=page, num_valid_rows=valid,
            return_valid_counts=True,
        )

    physical, counts = step()
    copies = runtime.index_group.shared_topk.swap_counts
    assert copies.sum().item() == rows * topk
    assert counts.tolist() == [topk] * rows
    torch.testing.assert_close(hot[physical.long()].cpu(), host[page:page + rows * topk].view(
        rows, topk, width))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        physical, counts = step()
    valid.fill_(rows - 1)
    logical.add_(1)
    graph.replay()
    assert copies.sum().item() == 0
    assert counts.tolist() == [topk] * (rows - 1) + [0]
    assert torch.all(physical[-1] == -1)
    valid.fill_(rows)
    graph.replay()
    assert copies.sum().item() == 1
    assert counts.tolist() == [topk] * rows
    torch.testing.assert_close(hot[physical.long()].cpu(), host[page + 1:page + 1 + rows * topk].view(
        rows, topk, width))
