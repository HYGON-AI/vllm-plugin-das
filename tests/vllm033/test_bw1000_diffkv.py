import math
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from hcu_vllm_das import diffkv_e5m2 as provider


def test_diffkv_packed_write_uses_read_dtype(monkeypatch):
    def initialize(impl, kv_cache_dtype, chunk_lookback=-1):
        impl.kv_cache_dtype = kv_cache_dtype
        impl.chunk_lookback = chunk_lookback
        impl.head_size, impl.num_kv_heads = 192, 3

    monkeypatch.setattr(provider.TritonAttentionImpl, "__init__", initialize)
    kernel = MagicMock()
    monkeypatch.setattr(provider, "reshape_and_cache_kernel_flash_diffkv", kernel)
    impl = provider.HcuDiffKVImpl(kv_cache_dtype="fp8_e5m2")
    assert impl.fp8_dtype == torch.float8_e5m2 and not impl.supports_quant_query_input
    cache = torch.zeros(2, 3, 16, 320, dtype=torch.uint8)
    layer = SimpleNamespace(head_size_v=128, _k_scale=torch.tensor(2.), _v_scale=torch.tensor(3.))
    impl.do_kv_cache_update(layer, torch.zeros(5, 3, 192), torch.zeros(5, 3, 128),
                            cache, torch.arange(5))
    kernel.__getitem__.assert_called_once_with((5, 3))
    args, kwargs = kernel.__getitem__.return_value.call_args
    assert args[2].dtype == impl.fp8_dtype and args[2].data_ptr() == cache.data_ptr()
    assert args[2].shape == (2, 16, 3, 320)
    assert args[4] is layer._k_scale and args[5] is layer._v_scale
    assert kwargs["page_stride"] == cache.stride(2) and kwargs["FP8_KV_CACHE"]
    with pytest.raises(NotImplementedError):
        provider.HcuDiffKVImpl(kv_cache_dtype="fp8_e5m2", chunk_lookback=1)


def test_diffkv_preserves_core_contract(monkeypatch):
    original = provider.TritonAttentionDiffKVBackend
    monkeypatch.setattr(original, "head_size_v", 128)
    provider.HcuDiffKVBackend.set_head_size_v(96)
    assert original.head_size_v == 96
    initialize = MagicMock(return_value=None)
    monkeypatch.setattr(provider.TritonAttentionDiffKVImpl, "__init__", initialize)
    provider.HcuDiffKVImpl(kv_cache_dtype="fp8_e4m3")
    initialize.assert_called_once_with(kv_cache_dtype="fp8_e4m3")
    native = MagicMock()
    monkeypatch.setattr(provider.TritonAttentionDiffKVImpl, "forward", native)
    impl = object.__new__(provider.HcuDiffKVImpl)
    impl.kv_cache_dtype = "fp8_e4m3"
    assert impl.forward(*([None] * 7)) is native.return_value
    native.assert_called_once()


@pytest.mark.parametrize("width,later_width", [(128, 64), (64, 128), (96, 128)])
def test_diffkv_reads_layer_width_on_prefix_reuse(monkeypatch, width, later_width):
    from vllm.v1.attention.backends import triton_attn

    def init_builder(builder, *args):
        builder.softmax_segm_output = torch.empty(2, 4, 16, 256)

    # The portable tier imports a ROCm wheel with all devices hidden.
    platform = SimpleNamespace(
        is_cuda=lambda: False, is_rocm=lambda: False, is_xpu=lambda: False,
        fp8_dtype=lambda: torch.float8_e4m3fn,
    )
    monkeypatch.setattr(triton_attn, "current_platform", platform)
    monkeypatch.setattr(provider.TritonAttentionMetadataBuilder, "__init__", init_builder)
    monkeypatch.setattr(provider.TritonAttentionDiffKVBackend, "head_size_v", 128)
    backend = provider.HcuDiffKVBackend
    backend.set_head_size_v(width)
    impl = backend.get_impl_cls()(4, 192, 1., 2, None, None, "fp8_e5m2")
    layer = SimpleNamespace(head_size_v=width, _k_scale=torch.tensor(2.), _v_scale=torch.tensor(3.))
    # Builders are created after the model has initialized all layers.
    backend.set_head_size_v(later_width)
    builder = backend.get_builder_cls()(SimpleNamespace(head_size_v=width), [], None, "cpu")
    scratch = builder.softmax_segm_output
    assert scratch.shape == (2, 4, 16, 1 << (width - 1).bit_length())

    # Include padding beyond V so an oversized slice cannot pass by clamping.
    cache = torch.zeros(1, 2, 16, 192 + 160, dtype=torch.uint8)
    key = torch.full((2, 2, 192), 4., dtype=torch.bfloat16)
    value = torch.full((2, 2, width), 9., dtype=torch.bfloat16)
    writer, reader = MagicMock(), MagicMock()
    monkeypatch.setattr(provider, "reshape_and_cache_kernel_flash_diffkv", writer)
    monkeypatch.setattr(provider, "unified_attention_diffkv", reader)
    impl.do_kv_cache_update(layer, key, value, cache, torch.arange(2))
    args, kwargs = writer.__getitem__.return_value.call_args
    assert kwargs["head_size_v"] == width
    packed = args[2][0, :2]
    packed[..., :192].copy_(args[0] / args[4])
    packed[..., 192:192 + width].copy_(args[1] / args[5])

    meta = MagicMock(num_actual_tokens=2, softmax_segm_output=scratch)
    query = torch.ones(3, 4, 192, dtype=torch.bfloat16)
    output = torch.empty(3, 4, width, dtype=torch.bfloat16)
    # No live K/V tensors are needed to read existing cache entries.
    assert impl.forward(layer, query, None, None, cache, meta, output) is output
    call = reader.call_args.kwargs
    assert call["q_descale"] is None and call["softmax_segm_output"] is scratch
    assert call["out"].shape == (2, 4, width)
    assert call["k"].dtype == call["v"].dtype == torch.float8_e5m2
    assert torch.equal(call["k"][0, :2].float() * call["k_descale"], key)
    assert torch.equal(call["v"][0, :2].float() * call["v_descale"], value)
    assert provider.TritonAttentionDiffKVBackend.head_size_v == later_width

    meta.softmax_segm_output = scratch[..., :32]
    with pytest.raises(ValueError, match="workspace"):
        impl.forward(layer, query, None, None, cache, meta, output)
    reader.assert_called_once()


@pytest.mark.hcu
@pytest.mark.skipif(os.getenv("VLLM033_HCU_TEST") != "1", reason="requires a prepared HCU node")
@torch.inference_mode()
def test_diffkv_e5m2_prefix_graph_replay(monkeypatch):
    # Reuse 32 cached tokens and replace only the last token on each replay.
    monkeypatch.setattr(provider.TritonAttentionDiffKVBackend, "head_size_v", 128)
    impl = provider.HcuDiffKVImpl(4, 192, 1., 2, None, None, "fp8_e5m2")
    provider.HcuDiffKVBackend.set_head_size_v(64)
    layer = SimpleNamespace(
        head_size_v=128, _k_scale=torch.tensor(.5, device="cuda"),
        _v_scale=torch.tensor(2., device="cuda"),
    )
    cache = torch.zeros(1, 2, 64, 320, device="cuda", dtype=torch.uint8)
    keys = torch.zeros(33, 2, 192, device="cuda", dtype=torch.bfloat16)
    values = torch.full((33, 2, 128), 2., device="cuda", dtype=torch.bfloat16)
    slots = torch.arange(33, device="cuda")
    impl.do_kv_cache_update(layer, keys[:-1], values[:-1], cache, slots[:-1])
    prefix = cache[:, :, :32].clone()
    query = torch.zeros(1, 4, 192, device="cuda", dtype=torch.bfloat16)
    query[..., 0] = 1
    output = torch.empty(1, 4, 128, device="cuda", dtype=torch.bfloat16)
    meta = SimpleNamespace(
        num_actual_tokens=1, max_query_len=1,
        query_start_loc=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([33], device="cuda", dtype=torch.int32),
        block_table=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
        seq_threshold_3D=1, num_par_softmax_segments=16,
        softmax_segm_output=torch.empty(1, 4, 16, 128, device="cuda", dtype=torch.float32),
        softmax_segm_max=torch.empty(1, 4, 16, device="cuda", dtype=torch.float32),
        softmax_segm_expsum=torch.empty(1, 4, 16, device="cuda", dtype=torch.float32),
    )

    def decode():
        impl.do_kv_cache_update(layer, keys[-1:], values[-1:], cache, slots[-1:])
        impl.forward(layer, query, None, None, cache, meta, output)

    for _ in range(3):
        decode()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode()
    for score, value in ((2., -4.), (1., 8.)):
        keys[-1, :, 0] = score
        values[-1].fill_(value)
        output.fill_(float("nan"))
        graph.replay()
        expected = (32 * 2 + math.exp(score) * value) / (32 + math.exp(score))
        reference = torch.full_like(output, expected, dtype=torch.float32)
        torch.testing.assert_close(output.float(), reference, rtol=.01, atol=.01)
        assert torch.equal(cache[:, :, :32], prefix)


@pytest.mark.parametrize("interleaved", [False, True])
def test_diffkv_kernel_reads_packed_heads_and_slots(monkeypatch, interleaved):
    kernel = MagicMock()
    monkeypatch.setattr(provider, "reshape_and_cache_kernel_flash_diffkv", kernel)
    impl = object.__new__(provider.HcuDiffKVImpl)
    impl.kv_cache_dtype, impl.fp8_dtype = "fp8_e5m2", torch.float8_e5m2
    impl.head_size, impl.num_kv_heads = 192, 2
    layer = SimpleNamespace(head_size_v=128, _k_scale=torch.tensor(1.), _v_scale=torch.tensor(1.))
    cache = torch.zeros(2, 2, 16, 320, dtype=torch.uint8)
    fused = torch.arange(3 * 2 * 320, dtype=torch.float32).view(3, -1)
    if interleaved:
        key, value = fused.view(3, 2, 320).split([192, 128], dim=-1)
    else:
        key, value = fused.split([2 * 192, 2 * 128], dim=-1)
        key, value = key.view(3, 2, 192), value.view(3, 2, 128)
    slots = torch.tensor([1, 7, 16, 8, -1, 9])[::2]
    impl.do_kv_cache_update(layer, key, value, cache, slots)
    args, kwargs = kernel.__getitem__.return_value.call_args
    for index, source, stride in ((0, key, "key_stride"), (1, value, "value_stride")):
        # The Core kernel uses head * width + channel within each token.
        actual = args[index].as_strided(source.shape, (kwargs[stride], source.size(2), 1))
        assert torch.equal(actual, source)
        if not interleaved:
            assert args[index].data_ptr() == source.data_ptr()
    assert torch.equal(args[3].as_strided(slots.shape, (1,)), slots)

    kernel.reset_mock()
    for invalid in (cache[..., :-1], cache[:, :1], cache.transpose(-1, -2)):
        with pytest.raises(ValueError, match="packed DiffKV"):
            impl.do_kv_cache_update(layer, key, value, invalid, slots)
    with pytest.raises(ValueError, match="packed DiffKV"):
        impl.do_kv_cache_update(layer, key, value[..., :64], cache, slots)
    impl.do_kv_cache_update(layer, key, value, cache, slots[:0])
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize("native_supported", [True, False])
def test_diffkv_activation_resolves_provider_before_registration(monkeypatch, native_supported):
    from vllm.v1.attention.backends import registry
    from hcu_vllm_das import diffkv_activation as activation

    # Keep the process-wide Core registration and Adapter lifecycle isolated.
    monkeypatch.setattr(registry, "_ATTN_OVERRIDES", {})
    backend = registry.AttentionBackendEnum.TRITON_ATTN_DIFFKV
    native = backend.get_class()
    monkeypatch.setattr(native, "supported_kv_cache_dtypes",
                        ["auto", "fp8_e5m2"] if native_supported else ["auto"])
    lifecycle = type(activation._lifecycle)(
        runtime_action=activation.ENTRY, error_type=activation.ExtensionCommitError,
    )
    monkeypatch.setattr(activation, "_lifecycle", lifecycle)
    context = SimpleNamespace(vllm_version="0.36.0")
    with monkeypatch.context() as unavailable:
        unavailable.setitem(sys.modules, provider.__name__, None)
        if native_supported:
            activation.activate(context)
        else:
            with pytest.raises(ModuleNotFoundError):
                activation.activate(context)
        assert not backend.is_overridden() and backend.get_class() is native
    for _ in range(2):
        activation.activate(context)
        activation.check_health()
        assert backend.get_class() is (native if native_supported else provider.HcuDiffKVBackend)
