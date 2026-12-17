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
