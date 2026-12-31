# SPDX-License-Identifier: Apache-2.0
"""Provider wiring for Core's model-owned Qwen4Exp sparse attention."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture(autouse=True)
def restore_qsa_installation(monkeypatch):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    originals = [
        (provider.qsa.Qwen4ExpQSAAttention, '__init__'),
        (provider.qsa.Qwen4ExpQSAAttention, 'get_kv_cache_config'),
        (provider.QSAIndexer, '_select'),
        (provider.qsa.Qwen4ExpQSAImpl, 'forward'),
        (provider.qsa.Qwen4ExpQSAImpl, 'do_kv_cache_update'),
        (CudaGraphManager, 'capture'),
        (GPUModelRunner, 'gather_batch_req_state'),
    ]
    originals = [(owner, name, getattr(owner, name)) for owner, name in originals]
    for owner, name, value in originals:
        monkeypatch.setattr(owner, name, value)
    yield
    monkeypatch.undo()
    assert all(getattr(owner, name) is value for owner, name, value in originals)


@pytest.mark.parametrize(
    ("num_speculative_tokens", "aligned_block_size", "ring_capacity"),
    [(3, 3200, 8), (7, 2208, 16)],
)
@pytest.mark.parametrize(("cache_dtype", "arch"), [
    ("fp8_e5m2", "gfx928"),
    ("fp8_e5m2", "gfx936"),
    ("fp8_e4m3", "gfx92a"),
    ("fp8_e4m3", "gfx938"),
    ("fp8_e4m3", "gfx946"),
])
def test_qwen4_fp8_keeps_bf16_indexer_and_routes_the_paged_cache(
    monkeypatch, num_speculative_tokens, aligned_block_size, ring_capacity,
    cache_dtype, arch,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from hcu_vllm_das.attention.qwen4_mixed_prefill import HcuMixedPrefillStateBackend
    from vllm.models.qwen4_exp.common.qsa_indexer import (
        QSACompressedKeyCache,
        QSARawKeyCache,
    )

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAImpl
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    reader = Mock()
    writer = Mock()
    monkeypatch.setattr(provider, "_load_vendor_qsa", lambda: (select, reader))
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
            raw_key_cache=QSARawKeyCache(prefix="raw", **side_cache_args),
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
    monkeypatch.setattr(implementation, "forward", implementation.forward)
    core_writer = Mock()
    monkeypatch.setattr(implementation, "do_kv_cache_update", core_writer)
    provider.install()
    cache_config = SimpleNamespace(cache_dtype=cache_dtype, block_size=16)
    compilation_config = SimpleNamespace(static_forward_context={})
    vllm_config = SimpleNamespace(
        cache_config=cache_config, compilation_config=compilation_config,
        num_speculative_tokens=num_speculative_tokens,
    )
    layer = SimpleNamespace(is_draft_layer=False)
    attention.__init__(layer, vllm_config=vllm_config, config=None, layer_id=3)
    assert cache_config.cache_dtype == cache_dtype
    assert layer.kv_cache_torch_dtype == torch.uint8
    assert layer.impl.kv_cache_dtype == cache_dtype
    assert not layer.use_fused_qsa_prepare
    assert layer.attn_backend.supports_kv_cache_dtype(cache_dtype)
    assert layer.indexer.raw_key_cache.get_attn_backend() is HcuMixedPrefillStateBackend

    # Core resolves the hybrid attention block size after model construction.
    cache_config.block_size = aligned_block_size
    raw_spec = layer.indexer.raw_key_cache.get_kv_cache_config(vllm_config).spec
    compressed_spec = layer.indexer.compressed_key_cache.get_kv_cache_config(
        vllm_config,
    ).spec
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
    main = SimpleNamespace(
        block_table=main_pages, num_actual_tokens=2, max_seq_len=32,
    )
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
    if cache_dtype == "fp8_e5m2":
        assert writer.call_args.args[2].shape == (2, 16, 2, 256)
        assert writer.call_args.args[5:] == (layer._k_scale, layer._v_scale)
        core_writer.assert_not_called()
    else:
        core_writer.assert_called_once_with(layer.impl, layer, key, key, kv, slots, positions=None)
        writer.assert_not_called()
    assert implementation.forward(
        layer.impl, layer, q, kv, main, out, token_to_req=token_to_req,
    ) is out
    assert reader.call_args.args[4] is main_pages
    assert reader.call_args.kwargs["kv_cache_dtype"] == cache_dtype
    assert reader.call_args.kwargs["k_scale"] is layer._k_scale
    assert reader.call_args.kwargs["v_scale"] is layer._v_scale
    assert reader.call_args.kwargs["out"].data_ptr() == out.data_ptr()

    selected = reader.call_args.args[3]
    assert selected.shape == (2, 32)
    assert selected.data_ptr() == idx.data_ptr()
    assert selected.stride(0) == idx.stride(0)

    # FULL replay reserves the full model-length capacity.
    main.max_seq_len = 32768
    implementation.forward(
        layer.impl, layer, q, kv, main, out, token_to_req=token_to_req,
    )
    assert reader.call_args.args[3].shape == idx.shape

    # Core 0.36 metadata no longer carries a host-side max_seq_len.
    del main.max_seq_len
    implementation.forward(layer.impl, layer, q, kv, main, out, token_to_req=token_to_req)
    assert reader.call_args.args[3].shape == idx.shape

    # The native FP8 G12 path preserves the real eight Q heads and scales.
    main.max_seq_len = 2144
    main.max_query_len = 512
    side.num_prefill_tokens = 512
    layer.indexer._metadata = lambda: (side, side)
    layer.topk_indices_buffer = torch.zeros((512, 2051), dtype=torch.int32)
    query = torch.ones((512, 8, 256), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    requests = torch.zeros(512, dtype=torch.int32)
    main.num_actual_tokens = 512
    kv = torch.zeros((2, 1, 16, 512), dtype=torch.uint8)
    reader.side_effect = lambda q, *args, out, **kwargs: out.copy_(q)
    implementation.forward(
        layer.impl, layer, query, kv, main, output, token_to_req=requests,
    )
    sent = reader.call_args.args[0]
    assert sent.shape[1] == 12
    torch.testing.assert_close(output, query, rtol=0, atol=0)
    assert not sent[:, 8:].count_nonzero()

    # Mixed and short steps retain the original eight-head caller.
    for context, prefill in ((4096, 511), (1024, 512)):
        main.max_seq_len = context
        side.num_prefill_tokens = prefill
        implementation.forward(
            layer.impl, layer, query, kv, main, output, token_to_req=requests,
        )
        assert reader.call_args.args[0].shape[1] == 8


@pytest.mark.parametrize(
    ("arch", "rows", "native_available", "use_vendor"),
    [
        ("gfx938", 512, True, True),
        ("gfx938", 511, True, False),
        ("gfx936", 512, True, False),
        ("gfx938", 512, False, False),
    ],
)
def test_qwen4_bf16_fused_selector_only_for_supported_large_batches(
    monkeypatch, arch, rows, native_available, use_vendor,
):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    attention = provider.qsa.Qwen4ExpQSAAttention
    indexer = provider.QSAIndexer
    implementation = provider.qsa.Qwen4ExpQSAImpl
    cache = SimpleNamespace(cache_dtype="bfloat16")
    compressed_keys = torch.empty((1, 800, 1, 128), dtype=torch.bfloat16)
    select = Mock(side_effect=lambda *args, **kwargs: kwargs["out"])
    core_select = Mock(side_effect=lambda _self, _q, _md, out: out)
    core_reader = implementation.forward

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
    monkeypatch.setattr(implementation, "forward", core_reader)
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
            metadata.logical_positions, metadata.seq_lens, 2048, 4, out=out,
        )
        core_select.assert_not_called()
        noncontiguous = torch.empty((2051, rows), dtype=torch.int32).T
        assert indexer._select(layer.indexer, query, metadata, noncontiguous) is noncontiguous
        core_select.assert_called_once_with(layer.indexer, query, metadata, noncontiguous)
        assert select.call_count == 1
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        core_select.reset_mock()
        assert indexer._select(layer.indexer, query, metadata, out) is out
        core_select.assert_called_once_with(layer.indexer, query, metadata, out)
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


@pytest.mark.parametrize("resident_size", [0, 17920], ids=["mirror", "resident"])
@pytest.mark.parametrize("n,full,heads", [(4, False, 16), (4, True, 24),
                                          (64, True, 24), (256, True, 24)])
def test_host_decode_preserves_target_reader_policy(monkeypatch, resident_size, n, full, heads):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    provider.install()
    monkeypatch.setattr(provider.qwen4_graph_dispatch, "in_target_full_capture", lambda: full)
    side = SimpleNamespace(num_decode_tokens=n, num_prefill_tokens=0)
    logical = torch.arange(2051, dtype=torch.int32).repeat(n, 1)
    layer = SimpleNamespace(
        is_draft_layer=False,
        indexer=SimpleNamespace(_metadata=lambda: (side, side)),
        topk_indices_buffer=logical, _k_scale=torch.tensor(1.), _v_scale=torch.tensor(1.),
    )
    metadata = SimpleNamespace(
        block_table=torch.tensor([[11, 17]], dtype=torch.int32), max_seq_len=8192,
        num_actual_tokens=n, max_query_len=4,
    )
    query = torch.randn((n, 16, 256), dtype=torch.bfloat16)
    out = torch.empty_like(query)
    kv = torch.zeros((2, 2, 1, 512), dtype=torch.uint8)
    slots = torch.zeros(n, dtype=torch.int32)
    physical = logical + 64
    k, v = torch.empty((40, 64, 2, 512), dtype=torch.uint8).chunk(2, -1)
    reader = SimpleNamespace(k=k, v=v, table=torch.arange(40).view(1, -1),
                             requests=torch.zeros_like(slots))
    host = SimpleNamespace(max_rows=n, rows_per_request=4, resident_size=resident_size,
                           reader=reader, resolve=Mock(return_value=physical))
    host.decode = Mock()
    vendor = Mock(side_effect=lambda q, *args, out, **kw: out.copy_(q))
    impl = SimpleNamespace(
        _hcu_qsa_reader=vendor, _hcu_hisparse=host, head_size=256,
        alibi_slopes=None, sinks=None, sliding_window=(-1, -1), kv_cache_dtype="fp8_e5m2",
    )
    provider.qsa.Qwen4ExpQSAImpl.forward(
        impl, layer, query, kv, metadata, out, token_to_req=slots,
    )
    host.decode.assert_not_called()
    vendor.assert_called_once()
    args = vendor.call_args.args
    assert args[0].shape == (n, heads, 256)
    if heads == 24:
        assert not args[0].unflatten(1, (2, 12))[:, :, 8:].count_nonzero()
    assert args[1] is k and args[2] is v and args[3] is physical
    assert args[4] is reader.table
    assert args[5].data_ptr() == reader.requests.data_ptr()
    assert host.resolve.call_args.args[3] is metadata.block_table
    torch.testing.assert_close(query, out, rtol=0, atol=0)


@pytest.mark.parametrize("enabled", [True, False])
def test_core_config_rejects_conflicts_before_cache_allocation(monkeypatch, enabled):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    attention = provider.qsa.Qwen4ExpQSAAttention
    monkeypatch.setattr(provider, "optional_custom_ops_allowed", lambda: enabled)
    provider.install()
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(hisparse_config=SimpleNamespace()),
        additional_config={"hcu_qwen4_hisparse": {}} if enabled else {},
    )
    error = "either Core HiSparse" if enabled else "requires custom ops"
    with pytest.raises(ValueError, match=error):
        attention.__init__(SimpleNamespace(), vllm_config=cfg, config=SimpleNamespace(), layer_id=0)
