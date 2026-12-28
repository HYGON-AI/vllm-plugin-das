# SPDX-License-Identifier: Apache-2.0
"""The packed router applies DP padding in dispatched token order."""

from types import SimpleNamespace
import sys

import torch


def test_packed_dp_router_uses_gathered_padding_order(monkeypatch):
    from hcu_vllm_das.moe import qwen4_softmax as routing

    def topk(weights, ids, slots, logits, renormalize):
        assert renormalize
        values, indices = logits.topk(ids.shape[1])
        weights.copy_(values.softmax(dim=-1))
        ids.copy_(indices)

    local_padding = torch.tensor([True, False, True])
    rank_rows = [3, 2]
    dp_metadata = SimpleNamespace(
        get_chunk_sizes_across_dp_rank=lambda: rank_rows,
    )
    context = SimpleNamespace(
        dp_metadata=dp_metadata, is_padding=local_padding,
    )

    def all_gatherv(mask, *, dim, sizes):
        assert dim == 0 and sizes == rank_rows
        assert mask.dtype == torch.uint8
        torch.testing.assert_close(mask, torch.tensor([1, 0], dtype=torch.uint8))
        return torch.tensor([0, 1, 0, 1, 0], dtype=torch.uint8)

    group = SimpleNamespace(rank_in_group=1, all_gatherv=all_gatherv)
    monkeypatch.setitem(sys.modules, "aiter", SimpleNamespace(topk_softmax=topk))
    monkeypatch.setattr(routing.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(routing, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(routing, "get_forward_context", lambda: context)
    monkeypatch.setattr(routing, "get_dp_group", lambda: group)

    original = routing.FusedTopKRouter(top_k=2, global_num_experts=4)
    router = routing.HcuPackedDpSoftmaxRouter(original)
    logits = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    weights, ids = router._compute_routing(
        torch.empty((5, 8)), logits, torch.int32
    )
    assert ids.tolist() == [[3, 2], [-1, -1], [3, 2], [-1, -1], [3, 2]]
    torch.testing.assert_close(
        weights.sum(dim=1), torch.tensor([1, 0, 1, 0, 1], dtype=torch.float32)
    )
