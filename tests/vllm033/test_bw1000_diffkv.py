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

    monkeypatch.setattr(provider.TritonAttentionImpl, "__init__", initialize)
    kernel = MagicMock()
    monkeypatch.setattr(provider, "reshape_and_cache_kernel_flash_diffkv", kernel)
    impl = provider.HcuDiffKVImpl(kv_cache_dtype="fp8_e5m2")
    assert impl.fp8_dtype == torch.float8_e5m2 and not impl.supports_quant_query_input
    cache = torch.zeros(2, 3, 16, 320, dtype=torch.uint8)
    layer = SimpleNamespace(_k_scale=torch.tensor(2.), _v_scale=torch.tensor(3.))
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


@pytest.mark.parametrize("interleaved", [False, True])
def test_diffkv_kernel_reads_packed_heads_and_slots(monkeypatch, interleaved):
    kernel = MagicMock()
    monkeypatch.setattr(provider, "reshape_and_cache_kernel_flash_diffkv", kernel)
    impl = object.__new__(provider.HcuDiffKVImpl)
    impl.kv_cache_dtype, impl.fp8_dtype = "fp8_e5m2", torch.float8_e5m2
    layer = SimpleNamespace(_k_scale=torch.tensor(1.), _v_scale=torch.tensor(1.))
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
    context = SimpleNamespace(vllm_version="0.33.0")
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
