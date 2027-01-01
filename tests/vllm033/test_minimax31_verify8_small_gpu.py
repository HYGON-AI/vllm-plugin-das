# SPDX-License-Identifier: Apache-2.0
"""Check the FlashMLA kernels used by unpadded small Verify8 batches."""

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required")


@pytest.fixture
def flash_ops():
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx938"):
        pytest.skip("gfx938 required")
    ops = pytest.importorskip("flash_mla.cuda")
    if not (hasattr(ops, "Verify8PageSelector") and hasattr(ops, "msa128_verify8_spans_int8")):
        pytest.skip("FlashMLA Verify8 kernels required")
    return ops


@pytest.mark.parametrize("requests", [1, 2, 4, 5, 6])
def test_small_verify8_selects_stock_pages(flash_ops, requests):
    from triton_tmp_dir.minimax31_prefill_triton import force_local_pages

    device = "cuda"
    pages = 1161
    rows = requests * 8
    generator = torch.Generator(device=device).manual_seed(42)
    query = torch.randn(rows, 4, 128, device=device, generator=generator).to(torch.float8_e4m3fn)
    cache = torch.empty((requests * pages, 1, 128, 128), device=device, dtype=query.dtype)
    for chunk in cache.split(128):
        chunk.copy_(torch.randn(chunk.shape, device=device, generator=generator).to(query.dtype))
    page_ids = (torch.arange(requests, device=device)[:, None] * pages
                + torch.arange(pages, device=device) * 37 % pages).flatten().int()
    ends = torch.arange(rows, device=device, dtype=torch.int32) % 8 + 147453
    q_lens = torch.full((requests,), 8, device=device, dtype=torch.int32)
    kv_lens = torch.full_like(q_lens, pages * 128)
    unit = torch.ones(1, device=device)
    selector = flash_ops.Verify8PageSelector(ends, page_ids, unit, pages)
    for _ in range(2):
        scores = flash_ops.msa128_stage1_page_max(
            query, cache, ends, True, -1, q_lens, kv_lens, None, page_ids,
            pages * 128, unit, unit, False, False, True,
        )
        force_local_pages(scores, ends, 1)
        expected = flash_ops.msa128_stage2_topk_select(scores, 16, pages, 0, 0, None, None)
        torch.testing.assert_close(selector.select(query, cache), expected, rtol=0, atol=0)
        ends.add_(128)


@pytest.mark.parametrize("requests", [1, 2, 4, 5, 6])
def test_small_verify8_spans_keep_requests_separate(flash_ops, requests):
    device = "cuda"
    dtype = torch.float8_e4m3fn
    query = torch.zeros((requests, 8, 64, 128), device=device).to(dtype)
    key = torch.zeros((requests, 128, 4, 128), device=device).to(dtype)
    codes = torch.arange(requests, device=device)[:, None] >> (torch.arange(128, device=device) % 3)
    sign = (2 * (codes % 2) - 1).float()
    value = sign[:, None, None, :].expand_as(key).contiguous().to(dtype)
    spans = torch.zeros((requests, 8, 4, 16, 4), device=device, dtype=torch.int32)
    spans[..., 0] = -1
    spans[..., 0, 0] = (torch.arange(requests, device=device) * 128)[:, None, None]
    spans[..., 0, 1] = spans[..., 0, 3] = 128
    out, scale = flash_ops.msa128_verify8_spans_int8(
        query, key, value, spans.flatten(-2), torch.ones(1, device=device),
    )
    expected = (127 * sign[:, None, None, :]).expand_as(out).to(torch.int8)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(scale, torch.full((requests * 8, 1), 1 / 127, device=device),
                               rtol=1e-6, atol=0)
