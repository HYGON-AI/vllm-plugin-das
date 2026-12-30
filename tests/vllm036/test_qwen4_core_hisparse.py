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
