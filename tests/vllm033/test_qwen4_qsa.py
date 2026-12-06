# SPDX-License-Identifier: Apache-2.0
"""Provider wiring for Core's model-owned Qwen4Exp sparse attention."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    ("num_speculative_tokens", "aligned_block_size", "ring_capacity"),
    [(3, 3200, 8), (7, 2208, 12)],
)
@pytest.mark.parametrize(("cache_dtype", "arch"), [
    ("fp8_e5m2", "gfx936"),
    ("fp8_e4m3", "gfx938"),
])
@pytest.mark.parametrize("selector_mode", ["default", "core", "fused"])
@pytest.mark.parametrize("strided_out", [False, True])
def test_qwen4_fp8_keeps_bf16_indexer_and_routes_the_paged_cache(
    monkeypatch, num_speculative_tokens, aligned_block_size, ring_capacity,
    cache_dtype, arch, selector_mode, strided_out,
):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_SELECT", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_BACKEND", raising=False)
    if selector_mode != "default":
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT",
                           "0" if selector_mode == "core" else "1")
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    def native_select(*args, **kwargs):
        out = kwargs["out"]
        if out is None:
            return torch.full((args[0].shape[0], 2051), 7, dtype=torch.int32)
        return out.fill_(7)

    select = Mock(side_effect=native_select)
    reader = Mock()
    writer = Mock()
    monkeypatch.setattr(provider, "_load_vendor_qsa", lambda: (select, reader))
    monkeypatch.setattr(provider, "_load_fp8_reader", lambda: reader, raising=False)
    monkeypatch.setattr(provider, "reshape_and_cache_e5m2", writer)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-"),
    )

    def init(layer, *, vllm_config, **kwargs):
        assert vllm_config.cache_config.cache_dtype == "auto"
        assert vllm_config.cache_config is not cache_config
        assert vllm_config.compilation_config is compilation_config
        side_cache_args = dict(
            head_size=128,
            dtype=torch.bfloat16,
            compress_ratio=4,
            cache_config=vllm_config.cache_config,
            vllm_config=vllm_config,
        )
        layer.indexer = SimpleNamespace(
            raw_key_cache=QSAKeyStateCache(prefix="raw", **side_cache_args),
            compressed_key_cache=QSACompressedKeyCache(
                prefix="compressed", **side_cache_args,
            ),
            token_topk=2048, compress_ratio=4,
        )
        layer.impl = SimpleNamespace(
            head_size=256, alibi_slopes=None, sinks=None, sliding_window=(-1, -1),
        )
        layer.use_fused_qsa_prepare = True

    original_select = Mock()
    monkeypatch.setattr(attention, "__init__", init)
    monkeypatch.setattr(indexer, "_select", original_select)
    monkeypatch.setattr(implementation, "forward_qsa", implementation.forward_qsa)
    core_writer = Mock()
    monkeypatch.setattr(implementation, "do_kv_cache_update", core_writer)
    health = provider.install()
    cache_config = SimpleNamespace(cache_dtype=cache_dtype, block_size=16)
    compilation_config = SimpleNamespace(static_forward_context={})
    vllm_config = SimpleNamespace(
        cache_config=cache_config, compilation_config=compilation_config,
        num_speculative_tokens=num_speculative_tokens,
    )
    layer = SimpleNamespace()
    attention.__init__(layer, vllm_config=vllm_config, config=None, layer_id=3)
    assert cache_config.cache_dtype == cache_dtype
    assert layer.kv_cache_torch_dtype == torch.uint8
    assert layer.impl.kv_cache_dtype == cache_dtype
    assert not layer.use_fused_qsa_prepare
    assert layer.attn_backend.supports_kv_cache_dtype(cache_dtype)

    # Core resolves the hybrid attention block size after model construction.
    cache_config.block_size = aligned_block_size
    raw_spec = layer.indexer.raw_key_cache.get_kv_cache_spec(vllm_config)
    compressed_spec = layer.indexer.compressed_key_cache.get_kv_cache_spec(
        vllm_config,
    )
    assert raw_spec.block_size == ring_capacity
    assert compressed_spec.block_size == aligned_block_size
    assert compressed_spec.tokens_per_state == 4
    assert raw_spec.dtype == compressed_spec.dtype == torch.bfloat16

    idx = torch.zeros((2, 4102 if strided_out else 2051), dtype=torch.int32)
    if strided_out:
        idx = idx[:, ::2]
    compressed_pages = torch.tensor([[1, 0]], dtype=torch.int32)
    main_pages = torch.tensor([[0, 1]], dtype=torch.int32)
    token_to_req = torch.zeros(2, dtype=torch.int32)
    positions = torch.arange(2, dtype=torch.int64)
    lengths = torch.tensor([2], dtype=torch.int32)
    side = SimpleNamespace(
        block_table=compressed_pages, token_to_req=token_to_req,
        logical_positions=positions, seq_lens=lengths,
    )
    main = SimpleNamespace(block_table=main_pages, num_actual_tokens=2)
    index_query = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    if selector_mode == "core":
        idx.fill_(-1)
        idx[:, :5] = torch.tensor([8, 2, -1, 6, 2], dtype=torch.int32)
    original_select.return_value = idx
    assert indexer._select(layer.indexer, index_query, side, idx) is idx
    if selector_mode == "core":
        select.assert_not_called()
        original_select.assert_called_once_with(layer.indexer, index_query, side, idx)
        # Native attention reduces values in selected-index order. Preserve
        # Core's selected multiset while fixing order and trailing padding.
        expected_indices = torch.full_like(idx, -1)
        expected_indices[:, :4] = torch.tensor([2, 2, 6, 8], dtype=torch.int32)
        assert torch.equal(idx, expected_indices)
    else:
        assert select.call_args.args[2] is compressed_pages
        assert select.call_args.kwargs["out"] is (None if strided_out else idx)
        assert select.call_args.kwargs["max_seq_len"] is None
        assert torch.equal(idx, torch.full_like(idx, 7))
    indexer._select(SimpleNamespace(), index_query, side, idx)
    assert original_select.call_count == (2 if selector_mode == "core" else 1)

    layer.topk_indices_buffer = idx
    layer._k_scale = torch.tensor(0.125)
    layer._v_scale = torch.tensor(0.25)
    key = torch.zeros((2, 2, 256), dtype=torch.bfloat16)
    q = torch.zeros((2, 24, 256), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    kv = torch.zeros((2, 2, 16, 512), dtype=torch.uint8)
    slots = torch.tensor([0, 17])
    implementation.do_kv_cache_update(layer.impl, layer, key, key, kv, slots)
    if cache_dtype == "fp8_e5m2":
        assert writer.call_args.args[2].shape == (2, 16, 2, 256)
        assert writer.call_args.args[5:] == (layer._k_scale, layer._v_scale)
        core_writer.assert_not_called()
    else:
        core_writer.assert_called_once_with(layer.impl, layer, key, key, kv, slots)
        writer.assert_not_called()
    assert implementation.forward_qsa(
        layer.impl, layer, q, None, None, kv, main, out, token_to_req,
    ) is out
    assert reader.call_args.args[4] is main_pages
    assert reader.call_args.kwargs["kv_cache_dtype"] == cache_dtype
    assert reader.call_args.kwargs["k_scale"] is layer._k_scale
    assert reader.call_args.kwargs["v_scale"] is layer._v_scale
    assert reader.call_args.kwargs["out"].data_ptr() == out.data_ptr()
    health()
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT",
                       "1" if selector_mode == "core" else "0")
    from hcu_adapter.extensions import ExtensionCommitError

    with pytest.raises(ExtensionCommitError, match="policy"):
        health()


@pytest.mark.parametrize(
    ("arch", "rows", "native_available", "use_vendor"),
    [
        ("gfx938", 512, True, True),
        ("gfx938", 511, True, False),
        ("gfx936", 512, True, False),
        ("gfx938", 512, False, False),
    ],
)
@pytest.mark.parametrize("policy", [None, "0"])
def test_qwen4_bf16_fused_selector_only_for_supported_large_batches(
    monkeypatch, arch, rows, native_available, use_vendor, policy,
):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QSA_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_SELECT", raising=False)
    if policy is not None:
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", policy)
    use_vendor = use_vendor and policy is None
    from hcu_vllm_das.attention import qwen4_qsa as provider

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    cache = SimpleNamespace(cache_dtype="bfloat16")
    compressed_keys = torch.empty((1, 800, 1, 128), dtype=torch.bfloat16)
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    core_select = Mock(side_effect=lambda _self, _q, _md, out: out)
    core_reader = implementation.forward_qsa

    def initialize(layer, *, vllm_config, **kwargs):
        assert vllm_config.cache_config is cache
        layer.indexer = SimpleNamespace(
            compressed_key_cache=SimpleNamespace(kv_cache=compressed_keys),
            token_topk=2048, compress_ratio=4,
        )
        layer.impl = SimpleNamespace()
        layer.use_fused_qsa_prepare = True

    monkeypatch.setattr(attention, "__init__", initialize)
    monkeypatch.setattr(indexer, "_select", core_select)
    monkeypatch.setattr(implementation, "forward_qsa", core_reader)
    monkeypatch.setattr(
        implementation, "do_kv_cache_update", implementation.do_kv_cache_update,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-"),
    )
    monkeypatch.setattr(
        provider, "_load_native_selector", lambda: select if native_available else None,
    )
    provider.install()
    layer = SimpleNamespace()
    attention.__init__(
        layer, vllm_config=SimpleNamespace(cache_config=cache), config=None, layer_id=3,
    )
    assert layer.use_fused_qsa_prepare
    assert not hasattr(layer.impl, "_hcu_qsa_reader")

    query = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    out = torch.empty((rows, 2051), dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=torch.zeros((1, 12), dtype=torch.int32),
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        logical_positions=torch.arange(rows),
        seq_lens=torch.tensor([rows], dtype=torch.int32),
    )
    assert indexer._select(layer.indexer, query, metadata, out) is out
    if use_vendor:
        select.assert_called_once_with(
            query, compressed_keys, metadata.block_table, metadata.token_to_req,
            metadata.logical_positions, metadata.seq_lens, 2048, 4, max_seq_len=None, out=out,
        )
        core_select.assert_not_called()
        noncontiguous = torch.empty((2051, rows), dtype=torch.int32).T
        assert indexer._select(layer.indexer, query, metadata, noncontiguous) is noncontiguous
        core_select.assert_called_once_with(layer.indexer, query, metadata, noncontiguous)
        assert select.call_count == 1
    else:
        core_select.assert_called_once_with(layer.indexer, query, metadata, out)
        select.assert_not_called()


def test_qwen4_bf16_native_selector_ignores_flash_attention_stubs(monkeypatch):
    from importlib.machinery import ModuleSpec
    import sys

    from hcu_adapter._base import LibStubFinder
    from hcu_vllm_das.attention import qwen4_qsa as provider

    finder = LibStubFinder("flash_attn")
    for name in ("flash_attn", "flash_attn.flash_attn_interface"):
        spec = ModuleSpec(name, finder, is_package=True)
        monkeypatch.setitem(sys.modules, name, finder.create_module(spec))

    provider._load_native_selector.cache_clear()
    try:
        assert provider._load_native_selector() is None
    finally:
        provider._load_native_selector.cache_clear()


@pytest.mark.parametrize("explicit", [None, "0", "1"])
def test_bf16_selector_does_not_require_an_fp8_reader(monkeypatch, explicit):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_QSA_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_QSA_FUSED_SELECT", raising=False)
    if explicit is not None:
        monkeypatch.setenv("VLLM_HCU_QSA_FUSED_SELECT", explicit)
    select = Mock()
    load_selector = Mock(return_value=select)
    load_reader = Mock(side_effect=AssertionError("BF16 must keep its Core reader"))
    monkeypatch.setattr(provider, "_load_vendor_selector", load_selector)
    monkeypatch.setattr(provider, "_load_fp8_reader", load_reader)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(gcnArchName="gfx936"))
    cache = SimpleNamespace(cache_dtype="auto")
    config = SimpleNamespace(cache_config=cache)
    original_reader = object()

    def init(layer, *, vllm_config, **kwargs):
        assert vllm_config is config
        layer.indexer = SimpleNamespace()
        layer.impl = original_reader

    attention = provider.qsa.Qwen4ExpQSAAttention
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    monkeypatch.setattr(attention, "__init__", init)
    monkeypatch.setattr(provider.QSAIndexer, "_select", provider.QSAIndexer._select)
    monkeypatch.setattr(implementation, "forward_qsa", implementation.forward_qsa)
    monkeypatch.setattr(implementation, "do_kv_cache_update",
                        implementation.do_kv_cache_update)
    health = provider.install()
    layer = SimpleNamespace()
    attention.__init__(layer, vllm_config=config, config=None, layer_id=0)
    assert layer.impl is original_reader
    load_reader.assert_not_called()
    if explicit == "1":
        load_selector.assert_called_once_with()
        assert layer.indexer._hcu_qsa_selector is select
    else:
        load_selector.assert_not_called()
        assert not hasattr(layer.indexer, "_hcu_qsa_selector")
    health()
