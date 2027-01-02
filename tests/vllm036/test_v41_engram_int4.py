# SPDX-License-Identifier: Apache-2.0
"""Offline coverage for V4.1 packed Engram loading and lookup."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm.models.deepseek_v41.amd.vl_model import _make_deepseek_v4_vl_weights_mapper
from vllm.models.deepseek_v41.common import engram as native

from hcu_vllm_das import v41_engram as pcp
from hcu_vllm_das.quantization import ct_w4a8
from hcu_vllm_das.v41_engram_int4 import (
    PrivateEngramLayout,
    _INT4_DUMMY_PACKED_ZERO,
    _lookup_int4,
    map_embedding_weights,
)


@pytest.fixture
def int4_layout(monkeypatch):
    from hcu_vllm_das import v41_engram_int4 as impl

    cfg = NS(quant_config=NS(engram_embed_int4=True),
             engram_config=NS(cpu_offload=True, dp_shared_memory=False, use_thp=False))
    monkeypatch.setattr(impl, "get_current_vllm_config", lambda: cfg)
    config = NS(engram_layer_ids=[1, 3], engram_num_embeddings=[128, 144],
                engram_max_ngram_size=3, engram_n_heads=2, engram_head_dim=256,
                engram_compressed_vocab_size=64, engram_pad_token_id=0,
                engram_vocab_size=16, quantization_config=dict(
                    engram_embed_quant="int4", engram_embed_scale_dtype="bf16",
                    engram_embed_block_size=32, engram_embed_layers=[1, 3]))
    return config, cfg


def test_private_layout_preserves_core_hashing(int4_layout):
    config, _ = int4_layout
    original = config.quantization_config.copy()
    with pytest.raises(ValueError, match="engram_embed_quant"):
        native.EngramLayout.from_config(config)
    expected = native.EngramLayout.from_config(NS(**{**vars(config), "quantization_config": {}}))
    result = PrivateEngramLayout.from_config(config)
    assert result.primes == expected.primes
    assert torch.equal(result.offsets, expected.offsets)
    assert result.row_bytes == 128 and not result.packed_fp4
    assert config.quantization_config == original


@pytest.mark.parametrize("key,value", [
    ("engram_embed_layers", [1]), ("engram_embed_block_size", 64),
    ("engram_embed_scale_dtype", "ue8m0"), ("engram_head_dim", 128),
    ("engram_embed_int4", False), ("cpu_offload", False),
    ("dp_shared_memory", True), ("use_thp", True),
])
def test_private_layout_fails_closed(int4_layout, key, value):
    config, cfg = int4_layout
    for obj in (config, cfg.quant_config, cfg.engram_config):
        if hasattr(obj, key):
            setattr(obj, key, value)
            break
    else:
        config.quantization_config[key] = value
    original = config.quantization_config.copy()
    with pytest.raises(ValueError, match="INT4 Engram|engram_embed_layers"):
        PrivateEngramLayout.from_config(config)
    assert config.quantization_config == original


@pytest.mark.parametrize("format_name", ["fp8", "mxfp4"])
def test_private_layout_delegates_native_formats(int4_layout, format_name):
    config, cfg = int4_layout
    cfg.engram_config = None
    config.quantization_config = {"engram_embed_quant": format_name}
    result = PrivateEngramLayout.from_config(config)
    assert result.packed_fp4 == (format_name == "mxfp4")
    assert result.row_bytes == (128 if result.packed_fp4 else 256)
    config.engram_layer_ids = []
    assert PrivateEngramLayout.from_config(config) is None


def table_for_rank(monkeypatch, rank, int4=True):
    cfg = NS(parallel_config=NS(data_parallel_size=1, prefill_context_parallel_size=8),
             engram_config=NS(cpu_offload=True, dp_shared_memory=False,
                              embedding_across_dp=False, use_thp=False),
             quant_config=NS(engram_embed_int4=int4))
    group = NS(world_size=8, rank_in_group=rank)
    monkeypatch.setattr(pcp, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(pcp, 'get_pcp_group', lambda: group)
    monkeypatch.setattr(pcp, 'get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(native, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(native, 'get_engram_dp_size', lambda: 1)
    monkeypatch.setattr(native, 'is_uva_available', lambda: True)
    monkeypatch.setattr(torch.accelerator, 'current_device_index', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: NS(multi_processor_count=64))
    monkeypatch.setattr(pcp.HcuV41PcpEmbedding, '_allocator',
                        staticmethod(lambda size: torch.empty(size, dtype=torch.uint8, device='cpu')))
    sizes = tuple(range(1, 25))
    return pcp.HcuV41PcpEmbedding(sum(sizes), 256, sizes, cpu_offload=True)


def tensors():
    return {
        'weight_shape': torch.tensor([300, 256], dtype=torch.int64),
        'weight_packed': torch.arange(300 * 32, dtype=torch.int32).view(300, 32),
        'weight_scale': torch.arange(300 * 8, dtype=torch.float32).view(300, 8).bfloat16(),
    }


def mapped(table, items):
    layers = [NS(engram=None), NS(engram=NS(embed_tokens=table))]
    entries = (('layers.1.engram.embed.' + name, data) for name, data in items)
    return map_embedding_weights(entries, layers)


@pytest.mark.parametrize('rank', range(8))
def test_native_pcp_shard_and_hcu_mapper(monkeypatch, rank):
    table = table_for_rank(monkeypatch, rank)
    data = tensors()
    mapper = _make_deepseek_v4_vl_weights_mapper('fp4', 'weight_scale')
    loaded = dict(mapper.apply(mapped(table, reversed(list(data.items())))))
    assert len(loaded) == 2
    first = sum(range(1, 3 * rank + 1))
    last = sum(range(1, 3 * rank + 4))
    assert table.table_bytes == (last - first) * 144 == table._packed.nbytes
    for name, param in table.named_parameters():
        tensor = loaded['language_model.model.layers.1.engram.embed_tokens.' + name]
        param.weight_loader(param, tensor)
        expected = data['weight_packed' if name == 'weight' else 'weight_scale']
        torch.testing.assert_close(param, expected[first:last], atol=0, rtol=0)
    table.weight.data = table.weight.clone()
    with pytest.raises(RuntimeError, match='storage was replaced'):
        table._storage()


@pytest.mark.parametrize("field", ["weight", "weight_scale_inv", "weight_scale", "scale"])
@pytest.mark.parametrize("alias_first", [True, False])
def test_reject_runtime_embedding_alias(monkeypatch, field, alias_first):
    table = table_for_rank(monkeypatch, 0)
    data = tensors()
    entries = [("layers.1.engram.embed." + k, v) for k, v in data.items()]
    target = "weight_packed" if field == "weight" else "weight_scale"
    alias = ("layers.1.engram.embed_tokens." + field, torch.zeros_like(data[target]))
    entries.insert(0 if alias_first else len(entries), alias)
    layers = [NS(), NS(engram=NS(embed_tokens=table))]
    with pytest.raises(ValueError, match="INT4 Engram.*embed_tokens"):
        list(map_embedding_weights(entries, layers))


def test_native_fp8_unchanged(monkeypatch):
    table = table_for_rank(monkeypatch, 0, int4=False)
    assert table.weight.dtype == torch.float8_e4m3fn
    assert table.weight_scale_inv.dtype == torch.uint8
    assert table.table_bytes == 6 * 264
    assert table.weight.dummy_weight_value == 1.0
    assert table.weight_scale_inv.dummy_weight_value == 127
    with patch.object(native.ParallelEngramEmbedding, 'lookup') as lookup:
        table.lookup(None, None, background=True)
    lookup.assert_called_once_with(None, None, background=True)


def test_int4_dummy_values_match_packed_encoding(monkeypatch):
    table = table_for_rank(monkeypatch, 0)
    assert table.weight.dummy_weight_value == _INT4_DUMMY_PACKED_ZERO
    assert table.weight_scale_inv.dummy_weight_value == 1.0

    packed = torch.full_like(table.weight, _INT4_DUMMY_PACKED_ZERO)
    nibbles = (packed[:, :, None] >> (4 * torch.arange(8))) & 15
    decoded = nibbles - 8
    assert torch.count_nonzero(decoded) == 0


@pytest.mark.parametrize('field', ['weight_packed', 'weight_scale', 'weight_shape'])
def test_invalid_or_missing_tensor(monkeypatch, field):
    table = table_for_rank(monkeypatch, 0)
    data = tensors()
    with pytest.raises(ValueError, match='duplicate'):
        list(mapped(table, [*data.items(), (field, data[field])]))
    orig = data.pop(field)
    with pytest.raises(ValueError, match='Missing'):
        list(mapped(table, data.items()))
    for bad in [orig.float(), orig[:-1], torch.zeros_like(orig) if field == 'weight_shape' else orig[:, :-1]]:
        data[field] = bad
        with pytest.raises(ValueError, match='Expected'):
            list(mapped(table, data.items()))


def test_unrelated_weights_and_empty_lookup(monkeypatch):
    table = table_for_rank(monkeypatch, 0)
    extra = [('layers.1.engram.wkv.weight', torch.ones(1)),
             ('model.embed_tokens.weight', torch.ones(1))]
    entries = [('layers.1.engram.embed.' + k, v) for k, v in tensors().items()]
    layers = [NS(), NS(engram=NS(embed_tokens=table))]
    result = map_embedding_weights(extra + entries, layers)
    assert list(result)[:2] == extra
    table.lookup(torch.empty(0, 24, dtype=torch.int32), torch.empty(0, 3, 256, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match='contiguous BF16'):
        table.lookup(torch.empty(1, 24, dtype=torch.int32), torch.empty(1, 3, 256, dtype=torch.uint8))


def test_cpu_interpreter_lookup(monkeypatch):
    # Include both signs, ties in BF16 rounding, unowned IDs, a padded head,
    # noncontiguous hashes, a partial tile and more than one persistent iteration.
    from triton.runtime.interpreter import InterpretedFunction
    from hcu_vllm_das import v41_engram_int4 as impl

    if not hasattr(_lookup_int4, "fn"):
        pytest.skip("Triton JIT is unavailable")
    table = table_for_rank(monkeypatch, 7)
    sparse_start = 336000000
    table.vocab_start_idx = sparse_start
    table.vocab_end_idx = sparse_start + table.part_num_embeddings
    table.n_hash_cols = 23
    table._num_sms = 2
    ids = torch.full((13, 2, 23), -1, dtype=torch.int32)[:, 0]
    ids[:, 21] = sparse_start + torch.arange(13)
    ids[0, 21] = sparse_start - 1
    ids[1, 21] = table.vocab_end_idx
    ids[:, 22] = table.vocab_end_idx - 1
    values = torch.arange(table.part_num_embeddings * 256).view(-1, 256) % 16
    bits = (values.view(-1, 32, 8) << (4 * torch.arange(8))).sum(-1)
    table.weight.copy_(bits.to(torch.int32))
    table.weight_scale_inv.copy_(torch.linspace(0.1, 0.45, table.part_num_embeddings * 8).view(-1, 8))
    ref = ((values - 8) * table.weight_scale_inv.float().repeat_interleave(32, dim=1)).bfloat16()
    out = torch.full((13, 3, 256), 99, dtype=torch.bfloat16)
    expected = torch.zeros_like(out)
    expected[2:, 0] = ref[2:13]
    expected[:, 1] = ref[-1]
    monkeypatch.setattr(impl, "_lookup_int4", InterpretedFunction(_lookup_int4.fn))
    monkeypatch.setattr(native.current_platform, "get_accelerator_view_from_cpu_tensor", lambda t: t)
    table.lookup(ids, out, background=True)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("key,value", [
    ("engram_embed_quant", "int8"), ("engram_embed_block_size", 64),
    ("engram_embed_scale_dtype", "fp32"),
])
def test_quantization_contract(monkeypatch, key, value):
    monkeypatch.setattr(ct_w4a8, "_is_hcu", lambda: True)
    cfg = dict(quant_method="compressed-tensors", engram_embed_quant="int4",
               engram_embed_block_size=32, engram_embed_scale_dtype="bf16")
    cfg[key] = value
    with patch('hcu_vllm_das.ct_w4a8_activation.check_health'), pytest.raises(ValueError, match='INT4 Engram'):
        ct_w4a8.HcuDSV41CTW4A8Config.from_config(cfg)
