# SPDX-License-Identifier: Apache-2.0
"""Validate batch-local gathering and IndexPool attention separately."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import sparse_backend as backend
from hcu_vllm_das.models.hy_v4_flash.compressed_indexer import FlashCompressedIndexer
from hcu_vllm_das.models.hy_v4_flash.index_prefill import (
    BatchPlan, plan_layout, rebase, should_stage, unpack,
)


def test_stage_cost_uses_query_work_and_distinct_contexts():
    assert should_stage(1024, 96000, 96000)
    assert not should_stage(32, 96000, 96000)
    assert should_stage(512, 4 * 59000, 59000)
    assert not should_stage(256, 4 * 59000, 59000)
    assert not should_stage(1024, 254000, 254000)
    assert not should_stage(160, 16 * 9984, 9984)
    assert should_stage(160, 16 * 7680, 7680)
    assert not should_stage(128, 0, 0)
    assert plan_layout([12], [-3], 128) is None
    assert plan_layout([], [], 64) is None
    assert plan_layout([2, 3], [65], 32) is None


def test_split_rows_choose_longest_table_and_keep_each_causal_bound():
    plan = plan_layout([9, 9, 7, 10, 10], [103, 565, 0, 128, 9], 128)
    assert plan.bounds == [(1, 0, 565), (3, 565, 128)]
    assert plan.segments == [(0, 103), (0, 565), (565, 0), (565, 128), (565, 9)]
    assert plan.count == 693 and plan.width == 565


def test_missing_request_ids_keep_rows_separate():
    meta = SimpleNamespace(num_prefills=2, num_actual_tokens=128)
    common = SimpleNamespace(seq_lens_cpu_upper_bound=torch.tensor([235, 18, 0]))
    backend.CompactPrefillMetadataBuilder._plan_index_prefill(meta, common)
    assert meta.index_prefill.layout.count == 253
    common.req_idx = [7, 7]
    backend.CompactPrefillMetadataBuilder._plan_index_prefill(meta, common)
    assert meta.index_prefill.layout.count == 235
    assert not meta.index_prefill.prepare(torch.ones(2, 2), 64, 64)


def test_decode_and_mixed_batches_are_not_staged():
    impl = object.__new__(backend.FlashSparseImpl)
    impl._hcu_compressed_h32_device = torch.device("cpu")
    impl.dcp_world_size = 1
    impl.need_to_return_lse_for_decode = False
    for prefills in (0, 1):
        meta = SimpleNamespace(num_prefills=prefills, num_decode_tokens=4)
        assert impl._index_prefill(None, None, None, meta) is None


on_hcu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires HIP and an FP8-capable GPU",
)


def _pages(num_pages=32):
    x = torch.empty((num_pages, 64, 656), device="cuda", dtype=torch.uint8)
    fp8 = torch.randn((num_pages, 64, 512), device=x.device).to(torch.float8_e4m3fn)
    x[..., :512].copy_(fp8.view(torch.uint8))
    scales = x[..., 512:528].view(torch.float32).uniform_(0.01, 0.05)
    pe = x[..., 528:].view(torch.bfloat16).normal_()
    ref = fp8.float() * scales.repeat_interleave(128, -1)
    return x, torch.cat((ref.bfloat16(), pe), -1).view(-1, 576)


@on_hcu
@pytest.mark.parametrize("block_size,stride", [(64, 64), (128, 192)])
def test_shared_prefix_disjoint_tails_and_masking(block_size, stride):
    pages, ref = _pages()
    device = pages.device
    plan = BatchPlan(plan_layout([0, 0, 9, 1], [37, 143, 0, 94], 128))
    table = torch.tensor([[5, -1, -1], [5, 2, 6], [-1, -1, -1], [5, 8, -1]],
                         device=device, dtype=torch.int32)
    assert plan.prepare(table, block_size, stride)
    slots = plan.slots
    assert plan.prepare(table, block_size, stride) and plan.slots is slots
    assert not plan.prepare(table, block_size, stride * 2)
    assert not plan.prepare(table, block_size * 2, stride)
    assert not plan.prepare(table.clone(), block_size, stride)
    workspace = ref.new_full((238, 576), 17)
    kv = unpack(pages, slots, workspace)
    assert kv.shape == (237, 1, 576)
    assert torch.all(workspace[-1] == 17)
    for segment, length, start in [(1, 143, 0), (3, 94, 143)]:
        pos = torch.arange(length, device=device)
        src = table[segment, pos // block_size] * stride + pos % block_size
        assert torch.equal(kv[start:start + length, 0], ref[src])
    owners = torch.tensor([0, 1, 2, 3, -1, 4], device=device, dtype=torch.int32)
    raw = torch.tensor([[-1, 36, 37, 93, 94, 142, 143, 999]], device=device,
                       dtype=torch.int32).repeat(6, 1)
    mapped = rebase(raw, owners, plan.segments, slots, len(ref))
    expect = torch.full_like(raw, -1)
    for i, (start, length) in enumerate(plan.layout.segments):
        valid = (raw[i] >= 0) & (raw[i] < length)
        expect[i, valid] = raw[i, valid] + start
    assert torch.equal(mapped, expect)
    damaged = slots.clone()
    damaged[0], damaged[36] = -1, len(ref)
    masked = rebase(raw, owners, plan.segments, damaged, len(ref))
    expect[(expect == 0) | (expect == 36)] = -1
    assert torch.equal(masked, expect)
    # New layers must see their own KV using the same slot table.
    pages, ref = _pages()
    assert torch.equal(unpack(pages, slots, workspace)[:, 0], ref[slots.long()])


@on_hcu
@pytest.mark.parametrize("n", [256, 1028, 2048])
def test_index_prefill_matches_unpacked_sparse_attention(n):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("requires the gfx936 sparse prefill provider")
    pages, ref = _pages(128)
    device = pages.device
    per_request = n // 4
    q = torch.randn((n, 32, 576), device=device, dtype=torch.bfloat16)
    table = torch.randperm(128, device=device).int().view(2, 64)
    table = table.repeat_interleave(2, 0)
    table[2:, :8] = table[0, :8]
    ids = torch.arange(4, device=device, dtype=torch.int32).repeat_interleave(per_request)
    lengths = [3049, 3985, per_request + 35, per_request + 113]
    positions = torch.tensor(lengths, device=device)[ids.long()] - per_request
    positions += torch.arange(n, device=device) % per_request
    logical = torch.arange(2048, device=device)[None, :] + positions[:, None] - 2047
    logical = logical.clamp_min(-1).int()
    saved = logical.clone()
    layout = plan_layout([6, 6, 2, 2], lengths, n)
    meta = SimpleNamespace(
        num_actual_tokens=n, num_prefills=4, num_decode_tokens=0, block_size=64,
        block_table=table, req_id_per_token=ids, index_prefill=BatchPlan(layout),
    )
    impl = object.__new__(backend.FlashSparseImpl)
    impl._hcu_compressed_h32_device = device
    impl._indexer = object.__new__(FlashCompressedIndexer)
    impl.dcp_world_size = 1
    impl.need_to_return_lse_for_decode = False
    impl.fp8_decode_padded_heads = 64
    impl._hcu_ops = backend.get_flashmla_ops()
    impl.softmax_scale = 1 / 16
    impl.sinks = torch.randn(32, device=device)
    impl.workspace_specs = []
    ws = ref.new_empty((layout.count, 576))
    with patch.object(backend, "current_workspace_manager") as manager:
        manager.return_value.get_simultaneous.return_value = (None, ws[:-1])
        assert impl._index_prefill(q, pages, logical, meta) is None
        manager.return_value.get_simultaneous.return_value = (None, ws)
        out, lse = impl._forward_fp8_kv_mixed_batch(q, pages, logical, meta)
    assert lse is None and torch.equal(logical, saved)
    blocks = table[ids[:, None].long(), logical.clamp_min(0).long() // 64]
    slots = (blocks * 64 + logical % 64).masked_fill_(logical < 0, -1)
    expected, _, _ = impl._hcu_ops.sparse_fwd(
        q, ref[:, None], slots[:, None], impl.softmax_scale, attn_sink=impl.sinks,
    )
    assert torch.equal(out, expected)


def test_paged_tiles_cover_the_query_without_a_short_tail():
    for n in (1025, 1931, 2048, 2049, 4097):
        spans = [range(n)[s] for s in backend._query_tiles(n)]
        assert [r for span in spans for r in span] == list(range(n))
        assert all(512 <= len(span) <= 1024 for span in spans)


@on_hcu
@pytest.mark.parametrize("n", [1025, 2048, 2049])
def test_paged_prefill_matches_full_width_kernel(n):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("requires gfx936 sparse FP8 attention")
    pages, _ = _pages(512)
    device = pages.device
    q = torch.randn((n, 64, 576), device=device, dtype=torch.bfloat16)[:, :32]
    table = torch.randperm(512, device=device).int().view(2, 256)
    req = (torch.arange(n, device=device) >= n // 3).int()
    logical = torch.randint(16384, (n, 2048), device=device, dtype=torch.int32)
    logical[:, -13:] = -1
    original = logical.clone()
    meta = SimpleNamespace(
        num_actual_tokens=n, num_prefills=2, num_decode_tokens=0, block_size=64,
        block_table=table, req_id_per_token=req,
    )
    impl = object.__new__(backend.FlashSparseImpl)
    impl._hcu_compressed_h32_device = device
    impl._indexer = object.__new__(FlashCompressedIndexer)
    impl.dcp_world_size = 1
    impl.need_to_return_lse_for_decode = False
    impl._hcu_use_resident_hisparse = False
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.fp8_decode_padded_heads = 64
    impl._hcu_ops = backend.get_flashmla_ops()
    impl._hcu_window_device = impl._hcu_small_head_device = None
    impl.softmax_scale = 1 / 16
    impl.sinks = torch.randn(32, device=device)
    slots = backend.triton_convert_req_index_to_global_index(req, table, logical)
    expected, _ = impl._fp8_flash_mla_kernel(q[None], pages, slots[None], None)
    out, lse = impl._forward_fp8_kv_mixed_batch(q, pages, logical, meta)
    assert lse is None and torch.equal(original, logical)
    torch.testing.assert_close(out, expected.squeeze(0), rtol=0, atol=0)
    meta.num_decode_tokens = 1
    assert impl._paged_index_prefill(q, pages, logical, meta) is None
    meta.num_decode_tokens = 0
    impl.need_to_return_lse_for_decode = True
    assert impl._paged_index_prefill(q, pages, logical, meta) is None
