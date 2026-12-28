# SPDX-License-Identifier: Apache-2.0
"""BF16 QSA reader routing through Core's sparse attention call."""

from importlib.machinery import ModuleSpec
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    ("rows", "dtype", "gfx938", "reader_available", "output_layout", "use_vendor"),
    [
        (512, torch.bfloat16, True, True, "standard", True),
        (511, torch.bfloat16, True, True, "standard", False),
        (512, torch.bfloat16, False, True, "standard", False),
        (512, torch.bfloat16, True, False, "standard", False),
        (512, torch.uint8, True, True, "standard", False),
        (512, torch.bfloat16, True, True, "strided", False),
    ],
)
def test_bf16_qsa_reader_uses_native_only_on_supported_batches(
    monkeypatch, rows, dtype, gfx938, reader_available, output_layout, use_vendor,
):
    from hcu_vllm_das.attention import qwen4_qsa_bf16 as provider

    q = torch.empty((rows, 8, 256), dtype=torch.bfloat16)
    kv = torch.empty((2, 3200, 1, 512), dtype=dtype)
    key, value = kv.split(256, dim=-1)
    indices = torch.empty((rows, 2051), dtype=torch.int32)
    block_table = torch.empty((1, 2), dtype=torch.int32)
    token_to_req = torch.empty(rows, dtype=torch.int32)
    out = (
        torch.empty_like(q) if output_layout == "standard"
        else torch.empty((rows, 8, 512), dtype=q.dtype)[..., ::2]
    )
    vendor = Mock(return_value=out)
    core = Mock(return_value=out)
    monkeypatch.setattr(provider, "_is_gfx938", lambda _device: gfx938)
    monkeypatch.setattr(
        provider, "_load_native_reader", lambda: vendor if reader_available else None,
    )
    monkeypatch.setattr(provider.ops, "qsa_sparse_paged_attention", core)
    provider.install()
    installed = provider.ops.qsa_sparse_paged_attention
    provider.install()
    assert provider.ops.qsa_sparse_paged_attention is installed

    args = (q, key, value, indices, block_table, token_to_req, out)
    assert installed(*args) is out
    if use_vendor:
        vendor.assert_called_once_with(*args)
        core.assert_not_called()
    else:
        core.assert_called_once_with(*args)
        vendor.assert_not_called()


def test_bf16_qsa_reader_rejects_callable_stubs(monkeypatch):
    from hcu_adapter._base import LibStubFinder
    from hcu_vllm_das.attention import qwen4_qsa_bf16 as provider

    finder = LibStubFinder("flash_attn")
    for name in ("flash_attn", "flash_attn.flash_attn_interface"):
        spec = ModuleSpec(name, finder, is_package=True)
        monkeypatch.setitem(sys.modules, name, finder.create_module(spec))
    provider._load_native_reader.cache_clear()
    try:
        assert provider._load_native_reader() is None

        wrapper = Mock()
        package = ModuleType("flash_attn")
        package.sparse_gqa_paged_attn_func = wrapper
        interface = ModuleType("flash_attn.flash_attn_interface")
        interface.flash_attn_cuda = ModuleType("flash_attn_2_cuda")
        interface.flash_attn_cuda.sparse_gqa_paged_attention = Mock()
        monkeypatch.setitem(sys.modules, package.__name__, package)
        monkeypatch.setitem(sys.modules, interface.__name__, interface)
        provider._load_native_reader.cache_clear()
        assert provider._load_native_reader() is wrapper
    finally:
        provider._load_native_reader.cache_clear()
