# SPDX-License-Identifier: Apache-2.0
"""Check HCU QSA against the Core 0.36 HiSparse API on CPU tensors."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.attention import qwen4_core_hisparse as qsa


def batch(n=4, d=2, resident=False):
    rows = torch.arange(32, dtype=torch.uint8).view(4, 2, 4)
    indexes = torch.tensor([[3, -1], [0, 1], [2, 3], [1, -1]], dtype=torch.int32)
    reqs = torch.tensor([0, 1, 2, 2], dtype=torch.int32)
    runtime = NS(request_state_indices=torch.tensor([2, 0, 1], dtype=torch.int32),
                 max_swap_rows=4, row_width=4, host_cache=rows)
    cache = NS(runtime=runtime, all_context_pages_on_device=resident,
               block_table=torch.tensor([[3], [2], [1]], dtype=torch.int32),
               view=NS(cache=rows))
    group = Mock(logical_topk_indices=torch.empty_like(indexes))
    group.physical_kv_cache.return_value = rows
    group.convert_logical_to_physical_topk.return_value = indexes[:d].flip(0)
    group.stage_prefill_rows.return_value = (rows.flip(0), cache.block_table, reqs[d:] - 2)
    layer = NS(index_group=group, hisparse_cache=cache, topk_indices_buffer=indexes,
               num_kv_heads=1, head_dim=2, impl=NS(_hcu_qsa_reader=Mock()),
               kv_cache_dtype='fp8_e5m2', _k_scale=torch.ones(1), _v_scale=torch.ones(1),
               layer_name='layer')
    metadata = NS(num_decode_tokens=d, num_actual_tokens=n, block_size=2)
    return layer, metadata, reqs


@pytest.mark.parametrize("resident", [True, False])
def test_mixed_read(resident):
    layer, meta, reqs = batch(resident=resident)
    group = layer.index_group
    q = torch.ones(6, 1, 2, dtype=torch.bfloat16)
    out = q.clone()
    qsa.attend(layer, q, meta, out, reqs)
    assert not out[4:].any()
    calls = layer.impl._hcu_qsa_reader.call_args_list
    for call in calls:
        assert call.kwargs['k_scale'] is layer._k_scale
        assert call.kwargs['kv_cache_dtype'] == layer.kv_cache_dtype
    if resident:
        assert len(calls) == 1
        assert calls[0].args[5].tolist() == [2, 0, 1, 1]
        group.stage_prefill_rows.assert_not_called()
        group.convert_logical_to_physical_topk.assert_not_called()
    else:
        assert len(calls) == 2
        assert calls[0].args[4].tolist() == [[0, 1, 2, 3]]
        assert calls[0].args[5].tolist() == [0, 0]
        assert calls[0].args[3].tolist() == [[0, 1], [3, -1]]
        assert group.logical_topk_indices[:2].tolist() == [[3, -1], [0, 1]]
        assert calls[1].args[3].tolist() == [[2, 3], [1, -1]]
        assert calls[1].args[5].tolist() == [0, 0]
        group.set_logical_topk_ready.assert_called_once_with(0)


def fp8_batch(n, d, kv_heads, resident=False):
    layer, meta, _ = batch(n=n, d=d, resident=resident)
    layer.is_draft_layer = False
    layer.num_kv_heads, layer.head_dim = kv_heads, 256
    cache = layer.hisparse_cache
    cache.runtime.row_width = kv_heads * 512
    cache.runtime.max_swap_rows = max(d, 1)
    rows = torch.zeros(4, 2, cache.runtime.row_width, dtype=torch.uint8)
    cache.view.cache = cache.runtime.host_cache = rows
    meta.max_query_len = max(1, n - d)
    side = NS(num_actual_tokens=n, num_decode_tokens=d, num_prefill_tokens=n - d,
              max_query_len=meta.max_query_len, max_seq_len=17)
    layer.indexer = NS(_metadata=lambda: (side, side))
    indices = torch.arange(65, dtype=torch.int32).expand(n, -1).clone()
    layer.topk_indices_buffer = indices
    group = layer.index_group
    group.logical_topk_indices = torch.empty_like(indices)
    group.physical_kv_cache.return_value = rows
    group.convert_logical_to_physical_topk.return_value = indices[:d] + 128
    reqs = torch.zeros(n, dtype=torch.int32)
    reqs[d:] = 1
    group.stage_prefill_rows.return_value = (rows, cache.block_table, reqs[d:] - 1)
    layer.impl._hcu_qsa_reader.side_effect = lambda q, *args, out, **kw: out.copy_(q)
    q = torch.randn(n + 1, 8 * kv_heads, 256, dtype=torch.bfloat16)
    return layer, meta, side, reqs, q


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("n,full,draft,bound,heads,width", [
    (4, True, False, 17, 12, 32),
    (256, True, False, None, 12, 65),
    (257, True, False, 0, 8, 65),
    (4, True, True, 16, 8, 16),
    (4, False, False, 80, 8, 65),
])
def test_core_decode_fp8_preserves_reader_policy(
    monkeypatch, kv_heads, n, full, draft, bound, heads, width,
):
    from hcu_vllm_das.attention import qwen4_graph_dispatch

    monkeypatch.setattr(qwen4_graph_dispatch, "in_target_full_capture", lambda: full)
    layer, meta, _, reqs, query = fp8_batch(n, n, kv_heads)
    layer.is_draft_layer = draft
    if bound is not None:
        meta.max_seq_len = bound
    output = torch.ones_like(query)
    qsa.attend(layer, query, meta, output, reqs)
    group = layer.index_group
    # Residency always receives full logical rows. Only the final physical
    # read may be cropped, and never to the indexer's transient length.
    assert torch.equal(group.logical_topk_indices, layer.topk_indices_buffer)
    vendor = layer.impl._hcu_qsa_reader
    vendor.assert_called_once()
    q, _, _, indices, table, requests = vendor.call_args.args
    assert q.shape == (n, heads * kv_heads, 256)
    if heads == 12:
        assert not q.unflatten(1, (kv_heads, 12))[:, :, 8:].count_nonzero()
    physical = group.convert_logical_to_physical_topk.return_value
    assert torch.equal(indices, physical[:, :width])
    assert indices.stride(0) == physical.stride(0)
    assert table.tolist() == [[0, 1, 2, 3]]
    assert not requests.any()
    torch.testing.assert_close(output[:n], query[:n], rtol=0, atol=0)
    assert not output[n:].any()


@pytest.mark.parametrize("n,d,limit", [(4, 4, 17), (515, 0, 2048)])
def test_fp8_reader_rollback_retains_original_geometry(monkeypatch, n, d, limit):
    from hcu_vllm_das.attention import qwen4_graph_dispatch

    # A stale FULL scope must not override the master switch.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(qwen4_graph_dispatch, "in_target_full_capture", lambda: d == n)
    layer, meta, side, reqs, query = fp8_batch(n, d, 1)
    meta.max_seq_len = side.max_seq_len = limit
    out = torch.empty_like(query)
    qsa.attend(layer, query, meta, out, reqs)
    reader = layer.impl._hcu_qsa_reader
    reader.assert_called_once()
    args = reader.call_args.args
    assert args[0].shape == (n, 8, 256)
    assert args[3].shape == (n, 65)
    torch.testing.assert_close(out[:n], query[:n], rtol=0, atol=0)


@pytest.mark.parametrize("resident,d,offset,spans", [
    (False, 0, None, [(515, 12)]),
    (False, 2, 2, [(2, 8), (513, 12)]),
    (False, 2, 3, [(2, 8), (1, 8), (512, 12)]),
    (False, 2, 4, [(2, 8), (513, 8)]),
    (True, 2, 3, [(3, 8), (512, 12)]),
])
def test_core_prefill_fp8_uses_batch_offsets_and_local_requests(
    monkeypatch, resident, d, offset, spans,
):
    from hcu_vllm_das.attention import qwen4_qsa

    monkeypatch.setattr(qwen4_qsa, "optional_custom_ops_allowed", lambda: True)
    layer, meta, side, reqs, query = fp8_batch(515, d, 1, resident)
    side.max_seq_len = 2048
    side._hcu_mixed_prefill_start = offset
    output = torch.ones_like(query)
    qsa.attend(layer, query, meta, output, reqs)
    calls = layer.impl._hcu_qsa_reader.call_args_list
    assert [tuple(c.args[0].shape[:2]) for c in calls] == spans
    mapped = torch.cat([c.args[5] for c in calls])
    expected = (layer.hisparse_cache.runtime.request_state_indices[reqs]
                if resident else torch.zeros_like(reqs))
    assert torch.equal(mapped, expected)
    torch.testing.assert_close(output[:-1], query[:-1], rtol=0, atol=0)
    assert not output[-1:].any()


def test_write_uses_device_slots_and_bounded_rows(monkeypatch):
    layer, meta, _ = batch()
    handle = layer.hisparse_cache
    slots = torch.tensor([4, 6])
    handle.write_target = Mock(return_value=(handle.view.cache, slots, 2))
    handle.finish_kv_update = Mock()
    monkeypatch.setattr(qsa, 'get_forward_context', lambda: NS(attn_metadata=[{'layer': meta}]))
    writer = Mock()
    x = torch.ones(6, 1, 2)
    qsa.write(layer, x, x, torch.arange(5), None, writer)
    layer.index_group.prepare_for_batch.assert_called_once_with(0, meta)
    handle.write_target.assert_called_once_with(4, 5)
    assert writer.call_args.args[2].shape == (2, 1, 2)
    assert writer.call_args.args[4].shape == (4, 1, 2, 4)
    assert writer.call_args.args[5] is slots
    handle.finish_kv_update.assert_called_once()


@pytest.mark.parametrize("size,stride", [(4, 6), (4, 7), (4, 4), (4, 8)])
def test_physical_rows_preserve_offset_and_padding(size, stride):
    width = 16
    span = 2 * stride + size
    storage = torch.arange(span * width + 7)
    rows = storage[7:].as_strided((3, size, width), (stride * width, width, 1))
    pages = qsa._physical_pages(rows)
    assert pages.data_ptr() == rows.data_ptr()
    assert pages.numel() == span * width
    if size == stride:
        assert pages is rows
    layer = NS()
    table, requests = qsa._identity(layer, pages, 4)
    assert qsa._identity(layer, pages, 2)[0] is table
    for block in range(3):
        for offset in range(size):
            page, token = divmod(block * stride + offset, pages.size(1))
            actual = pages[table[requests[0], page], token]
            assert torch.equal(actual, rows[block, offset])


@pytest.mark.parametrize("stride", [(17, 4, 1), (8, 4, 1), (16, 1, 4)])
def test_invalid_physical_layout_raises(stride):
    rows = torch.empty(64).as_strided((3, 4, 4), stride)
    with pytest.raises(ValueError, match="physical row"):
        qsa._physical_pages(rows)


def test_decode_padding_does_not_reach_prefill():
    layer, meta, reqs = batch(n=2, d=2)
    q = torch.ones(4, 1, 2, dtype=torch.bfloat16)
    out = q.clone()
    qsa.attend(layer, q, meta, out, reqs)
    assert not out[2:].any()
    layer.index_group.stage_prefill_rows.assert_not_called()
    layer.impl._hcu_qsa_reader.assert_called_once()
    assert layer.impl._hcu_qsa_reader.call_args.args[0].shape[0] == 2


def test_bind_and_spec_preserve_core_manager(monkeypatch):
    from dataclasses import make_dataclass

    layer, _, _ = batch()
    layer.indexer = NS(output_width=5)
    layer.attn_backend = type("Backend", (), {})
    layer.use_fused_qsa_prepare = True
    group = Mock(logical_topk_indices=torch.empty((3, 5), dtype=torch.int32))
    builder = Mock(return_value=group)
    monkeypatch.setattr(qsa, "build_qsa_hisparse_index_group", builder)
    cfg = NS()
    qsa.bind(layer, cfg, NS(indexer_compress_ratio=2, indexer_budget=4))
    assert builder.call_args.args == (cfg, 2, 2)
    assert builder.call_args.kwargs["row_width"] == 4
    assert layer.hisparse_cache is group.cache.return_value
    assert layer.attn_backend.get_builder_cls() is qsa.Qwen4ExpQSAHiSparseMetadataBuilder
    assert not layer.use_fused_qsa_prepare
    spec = make_dataclass("Spec", ["cache_role", "topk_buffer_width", "is_index_group_leader"])
    config = make_dataclass("Config", ["spec", "manager_config"])(spec(None, 0, False), object())
    sparse = qsa.sparse_spec(layer, config)
    assert sparse.manager_config is config.manager_config
    assert sparse.spec.cache_role is qsa.SparseCacheRole.SPARSE
    assert sparse.spec.topk_buffer_width == 5 and sparse.spec.is_index_group_leader
    assert config.spec.cache_role is None
