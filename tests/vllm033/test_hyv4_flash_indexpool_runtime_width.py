# SPDX-License-Identifier: Apache-2.0
"""Vary the number of visible pages across the Triton alignment boundary."""

import pytest
import torch


@pytest.mark.hcu
@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU"
)
def test_expanded_logits_runtime_width():
    from hcu_vllm_das.models.hy_v4_flash.pcp_mqa_expand import expanded_logits

    n, heads, dim = 8, 16, 128
    batch, capacity = 2, 32
    pages = batch * capacity
    rng = torch.Generator().manual_seed(936)

    # Small integer values keep all products, sums and scales exact.
    def values(*shape):
        return torch.randint(-2, 3, shape, generator=rng).float()

    keys = values(pages, 64, dim)
    scales = torch.randint(1, 4, (pages, 64), generator=rng).float()
    queries = values(n, heads, dim)
    weights = values(n, heads)
    cache = torch.empty((pages, 64, 132), dtype=torch.uint8)
    flat = cache.flatten(1)
    dtype = torch.float8_e4m3fn
    flat[:, :8192].copy_(keys.to(dtype).view(torch.uint8).flatten(1))
    flat[:, 8192:].copy_(scales.view(torch.uint8))
    table = torch.randperm(pages, generator=rng).int().view(batch, capacity)
    owners = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.int64)

    q = queries.to(dtype).unsqueeze(1).cuda()
    cache, w = cache.cuda(), weights.cuda()
    owner, page_table = owners.cuda(), table.cuda()
    for columns in (15, 16, 17, 8, 1, 32, 15):
        width = 64 * columns
        lengths = torch.tensor(
            [width, width - 1, 1, 0, width // 2, width, 33, 0], dtype=torch.int32
        )
        ids = table[owners, :columns].long()
        k = keys[ids].flatten(1, 2)
        scale = scales[ids].flatten(1)
        dots = torch.bmm(k, queries.transpose(1, 2))
        expected = (dots.relu() * weights[:, None]).sum(-1) * scale
        expected.masked_fill_(torch.arange(width)[None] >= lengths[:, None], 0)
        actual = expanded_logits(
            q, cache, w, lengths.cuda(), owner, page_table, width
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
