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
def test_qwen4_e5m2_keeps_bf16_indexer_and_routes_the_paged_cache(
    monkeypatch, num_speculative_tokens, aligned_block_size, ring_capacity,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    reader = Mock()
    writer = Mock()
    monkeypatch.setattr(provider, "_load_vendor_qsa", lambda: (select, reader))
    monkeypatch.setattr(provider, "reshape_and_cache_e5m2", writer)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda _: SimpleNamespace(gcnArchName="gfx936:sramecc+:xnack-"),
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
    monkeypatch.setattr(
        implementation, "do_kv_cache_update", implementation.do_kv_cache_update,
    )
    provider.install()
    cache_config = SimpleNamespace(cache_dtype="fp8_e5m2", block_size=16)
    compilation_config = SimpleNamespace(static_forward_context={})
    vllm_config = SimpleNamespace(
        cache_config=cache_config, compilation_config=compilation_config,
        num_speculative_tokens=num_speculative_tokens,
    )
    layer = SimpleNamespace()
    attention.__init__(layer, vllm_config=vllm_config, config=None, layer_id=3)
    assert cache_config.cache_dtype == "fp8_e5m2"
    assert layer.kv_cache_torch_dtype == torch.uint8
    assert layer.impl.kv_cache_dtype == "fp8_e5m2"
    assert not layer.use_fused_qsa_prepare
    assert layer.attn_backend.supports_kv_cache_dtype("fp8_e5m2")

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

    idx = torch.zeros((2, 2051), dtype=torch.int32)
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
    assert indexer._select(layer.indexer, index_query, side, idx) is idx
    assert select.call_args.args[2] is compressed_pages
    assert select.call_args.kwargs["out"] is idx
    indexer._select(SimpleNamespace(), index_query, side, idx)
    original_select.assert_called_once()

    layer.topk_indices_buffer = idx
    layer._k_scale = torch.tensor(0.125)
    layer._v_scale = torch.tensor(0.25)
    key = torch.zeros((2, 2, 256), dtype=torch.bfloat16)
    q = torch.zeros((2, 24, 256), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    kv = torch.zeros((2, 2, 16, 512), dtype=torch.uint8)
    slots = torch.tensor([0, 17])
    implementation.do_kv_cache_update(layer.impl, layer, key, key, kv, slots)
    assert writer.call_args.args[2].shape == (2, 16, 2, 256)
    assert writer.call_args.args[5:] == (layer._k_scale, layer._v_scale)
    assert implementation.forward_qsa(
        layer.impl, layer, q, None, None, kv, main, out, token_to_req,
    ) is out
    assert reader.call_args.args[4] is main_pages
    assert reader.call_args.kwargs["kv_cache_dtype"] == "fp8_e5m2"
    assert reader.call_args.kwargs["k_scale"] is layer._k_scale
    assert reader.call_args.kwargs["v_scale"] is layer._v_scale
    assert reader.call_args.kwargs["out"].data_ptr() == out.data_ptr()
