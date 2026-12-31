# SPDX-License-Identifier: Apache-2.0
"""Verify FlashMLA window packing independently of the attention reduction."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import sparse_backend as backend
from hcu_vllm_das.models.hy_v4_flash.swa import FlashWindowIndexer, window_indices
from hcu_vllm_das.models.hy_v4_flash.window_prefill import pack_windows


@pytest.mark.parametrize(
    ("rows", "sizes"),
    [(513, [513]), (1024, [1024]), (1025, [513, 512]), (2048, [1024, 1024]),
     (2049, [683, 683, 683])],
)
def test_packed_rows_share_keys_across_balanced_tiles(rows, sizes):
    keys = torch.arange(rows).flip(0)
    q = torch.arange(rows * 2).view(rows, 2, 1)[:, :1]
    ids = torch.arange(rows).view(rows, 1, 1)
    calls = []

    def sparse(query, kv, private, scale, *, attn_sink):
        assert kv is keys and attn_sink is None
        assert query.is_contiguous() and query.shape == private.shape
        calls.append(len(query))
        result = query + keys[private]
        private.fill_(-1)  # Some providers reorder their private indices.
        return result, None, None

    impl = SimpleNamespace(
        _hcu_ops=SimpleNamespace(sparse_fwd=sparse), softmax_scale=0.125,
        _sinks_for_query=lambda *args: None,
    )
    got = backend.FlashSparseImpl._packed_prefill(impl, q, keys, ids.clone())
    assert calls == sizes and torch.equal(got, q + keys[ids])
    assert torch.equal(ids.flatten(), torch.arange(rows))


def test_decode_and_mixed_batches_keep_paged_attention():
    impl = object.__new__(backend.FlashSparseImpl)
    impl._hcu_window_device = torch.device("cpu")
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.dcp_world_size = 1
    impl.need_to_return_lse_for_decode = False
    for prefills in (0, 1):
        metadata = SimpleNamespace(num_prefills=prefills, num_decode_tokens=3)
        assert impl._window_prefill(None, None, None, metadata) is None


on_hcu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires HIP and a device supporting FP8 MLA",
)


def _pages():
    x = torch.empty((64, 64, 656), device="cuda", dtype=torch.uint8)
    fp8 = torch.randn((64, 64, 512), device=x.device).to(torch.float8_e4m3fn)
    x[..., :512].copy_(fp8.view(torch.uint8))
    scales = x[..., 512:528].view(torch.float32).uniform_(0.01, 0.05)
    pe = x[..., 528:].view(torch.bfloat16).normal_()
    ref = fp8.float() * scales.repeat_interleave(128, -1)
    return x, torch.cat((ref.bfloat16(), pe), -1).view(-1, 576)


@on_hcu
@pytest.mark.parametrize("lengths", [(512, 512), (3, 0, 9, 17), (1,), (0, 1, 2)])
def test_union_keeps_each_segments_slots_and_padding(lengths):
    pages, reference = _pages()
    owners = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32), torch.tensor(lengths)
    ).cuda()
    # Consecutive segments can belong to separate requests, or to two PCP
    # pieces of one request. Their physical pages need not be adjacent.
    p = torch.cat([
        torch.arange(n, device="cuda") + (0 if i % 2 else 729)
        for i, n in enumerate(lengths)
    ])
    table = torch.randperm(64, device="cuda").int().reshape(2, 32)
    logical = window_indices(p, 512, 512)
    block = table[(owners.long() % 2)[:, None], logical.clamp_min(0).long() // 64]
    physical = (block * 64 + logical % 64).masked_fill_(logical < 0, -1)
    count = sum(lengths) + 511 * len(lengths)
    ws = torch.empty((count + 1, 576), dtype=torch.bfloat16, device="cuda")
    ws[-1].fill_(17)
    blocks = table[torch.arange(len(lengths), device="cuda") % 2]
    kv, mapped = pack_windows(
        pages, logical, owners, blocks, len(lengths), 64, 64, ws
    )
    assert kv.shape == (count, 1, 576)
    assert torch.all(ws[-1] == 17)
    assert torch.equal(mapped[:, 0] == -1, physical == -1)
    assert mapped.min() >= -1 and mapped.max() < count
    for old, new in zip(physical.split(32), mapped[:, 0].split(32)):
        active = old >= 0
        assert torch.equal(reference[old[active].long()], kv[new[active].long(), 0])


@on_hcu
@pytest.mark.parametrize("rows", [128, 1025, 2048])
def test_real_window_prefill_matches_unpacked_attention(rows):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("requires the gfx936 sparse prefill provider")
    pages, reference = _pages()
    device = pages.device
    first = rows // 2
    q = torch.randn((rows, 64, 576), device=device, dtype=torch.bfloat16)
    positions = torch.cat((torch.arange(first), torch.arange(891, 891 + rows - first))).to(device)
    logical = window_indices(positions, 512, 2048)
    saved = logical.clone()
    ids = (torch.arange(rows, device=device) >= first).int()
    table = torch.randperm(64, device=device).int().view(2, 32)
    meta = SimpleNamespace(
        num_actual_tokens=len(q), num_prefills=2, num_decode_tokens=0,
        block_size=64, block_table=table, req_id_per_token=ids,
        query_start_loc=torch.tensor([0, first, rows], device=device, dtype=torch.int32),
    )
    impl = object.__new__(backend.FlashSparseImpl)
    impl._hcu_window_device = device
    impl._hcu_window_h64 = True
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.dcp_world_size = 1
    impl._indexer = FlashWindowIndexer(512, logical, "test")
    impl.fp8_decode_padded_heads = 64
    impl.need_to_return_lse_for_decode = False
    impl._hcu_ops = backend.get_flashmla_ops()
    impl.sinks = torch.randn(64, device=device)
    impl.softmax_scale = 1 / 16
    impl.workspace_specs = []
    workspace = q.new_empty((len(q) + 1022, 576))
    with patch.object(backend, "current_workspace_manager") as manager:
        manager.return_value.get_simultaneous.return_value = (None, workspace[:1])
        assert impl._window_prefill(q, pages, logical, meta) is None
        manager.return_value.get_simultaneous.return_value = (None, workspace)
        out = impl._window_prefill(q, pages, logical, meta)
    assert torch.equal(logical, saved)
    ids_k = logical[:, :512]
    blocks = table[ids[:, None].long(), ids_k.clamp_min(0).long() // 64]
    slots = (blocks * 64 + ids_k % 64).masked_fill_(ids_k < 0, -1)
    expected, _, _ = impl._hcu_ops.sparse_fwd(
        q, reference[:, None], slots[:, None], impl.softmax_scale, attn_sink=impl.sinks,
    )
    assert torch.equal(out, expected)
